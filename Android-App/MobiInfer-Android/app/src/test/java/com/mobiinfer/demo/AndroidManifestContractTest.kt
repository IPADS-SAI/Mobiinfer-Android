package com.mobiinfer.demo

import java.io.File
import javax.xml.parsers.DocumentBuilderFactory
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.w3c.dom.Element

class AndroidManifestContractTest {
    @Test
    fun foregroundCallAndAccessibilityDeclarationsMatchRuntimeRequirements() {
        val manifest = listOf(
            File("src/main/AndroidManifest.xml"),
            File("app/src/main/AndroidManifest.xml"),
            File("Android-App/MobiInfer-Android/app/src/main/AndroidManifest.xml"),
        ).first(File::isFile)
        val document = DocumentBuilderFactory.newInstance().apply { isNamespaceAware = true }
            .newDocumentBuilder().parse(manifest)
        val android = "http://schemas.android.com/apk/res/android"
        fun attributes(tag: String): Map<String, Element> {
            val nodes = document.getElementsByTagName(tag)
            return (0 until nodes.length).map { nodes.item(it) as Element }
                .associateBy { it.getAttributeNS(android, "name") }
        }
        val services = attributes("service")
        val download = services.getValue(".ModelDownloadService")
        assertEquals("false", download.getAttributeNS(android, "exported"))
        assertEquals("dataSync", download.getAttributeNS(android, "foregroundServiceType"))
        assertTrue("android.permission.FOREGROUND_SERVICE_DATA_SYNC" in attributes("uses-permission"))
        val screen = services.getValue(".OmniScreenShareService")
        assertEquals("false", screen.getAttributeNS(android, "exported"))
        assertEquals(setOf("mediaProjection", "microphone"),
            screen.getAttributeNS(android, "foregroundServiceType").split('|').toSet())
        assertEquals("specialUse",
            services.getValue(".LocalApiForegroundService").getAttributeNS(android, "foregroundServiceType"))
        val accessibility = services.getValue(".OmniAccessibilityService")
        assertEquals("true", accessibility.getAttributeNS(android, "exported"))
        assertEquals("android.permission.BIND_ACCESSIBILITY_SERVICE",
            accessibility.getAttributeNS(android, "permission"))
        assertTrue(attributes("uses-permission").keys.containsAll(listOf(
            "android.permission.VIBRATE", "com.android.alarm.permission.SET_ALARM",
            "android.permission.SYSTEM_ALERT_WINDOW", "android.permission.FOREGROUND_SERVICE_MEDIA_PROJECTION",
            "android.permission.FOREGROUND_SERVICE_MICROPHONE",
        )))
    }
}
