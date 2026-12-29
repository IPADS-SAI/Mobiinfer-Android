package com.mobiinfer.demo

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.w3c.dom.Document
import org.w3c.dom.Element
import java.io.File
import javax.xml.parsers.DocumentBuilderFactory

class SecurityConfigXmlTest {

    private val expectedExclusions = setOf(
        "sharedpref:.",
        "file:models/",
        "file:imported-models/",
        "file:kv_snapshots/",
        "file:conversations/",
        "file:generated_images/",
        "file:h3_videos/",
        "file:pipeline.log"
    )

    private fun resXmlFile(name: String): File {
        val candidates = listOf(
            File("src/main/res/xml/$name"),
            File("app/src/main/res/xml/$name")
        )
        return candidates.firstOrNull { it.isFile }
            ?: error("Could not locate res/xml/$name from ${File(".").absolutePath}")
    }

    private fun manifestFile(): File {
        val candidates = listOf(
            File("src/main/AndroidManifest.xml"),
            File("app/src/main/AndroidManifest.xml")
        )
        return candidates.firstOrNull { it.isFile }
            ?: error("Could not locate AndroidManifest.xml from ${File(".").absolutePath}")
    }

    private fun parseXml(file: File): Document {
        val dbf = DocumentBuilderFactory.newInstance().apply {
            isNamespaceAware = true
            runCatching { setFeature("http://apache.org/xml/features/disallow-doctype-decl", true) }
        }
        return dbf.newDocumentBuilder().parse(file)
    }

    private fun extractExclusions(parent: Element): Set<String> {
        val nodes = parent.getElementsByTagName("exclude")
        val out = mutableSetOf<String>()
        for (i in 0 until nodes.length) {
            val el = nodes.item(i) as Element
            out += "${el.getAttribute("domain")}:${el.getAttribute("path")}"
        }
        return out
    }

    @Test
    fun networkSecurityConfig_blocksGlobalCleartextAndAllowsLoopbackOnly() {
        val doc = parseXml(resXmlFile("network_security_config.xml"))
        val baseConfigs = doc.getElementsByTagName("base-config")
        assertEquals("Expected single <base-config>", 1, baseConfigs.length)
        val baseConfig = baseConfigs.item(0) as Element
        assertEquals("false", baseConfig.getAttribute("cleartextTrafficPermitted"))

        val domainConfigs = doc.getElementsByTagName("domain-config")
        assertEquals("Expected single loopback <domain-config>", 1, domainConfigs.length)
        val domainConfig = domainConfigs.item(0) as Element
        assertEquals("true", domainConfig.getAttribute("cleartextTrafficPermitted"))

        val domains = domainConfig.getElementsByTagName("domain")
        val allowed = mutableSetOf<String>()
        for (i in 0 until domains.length) {
            val d = domains.item(i) as Element
            assertEquals(
                "Loopback domain must not allow subdomains",
                "false",
                d.getAttribute("includeSubdomains")
            )
            allowed += d.textContent.trim()
        }
        assertEquals(setOf("127.0.0.1", "localhost"), allowed)
    }

    @Test
    fun backupRules_excludesSensitivePrefsModelsSnapshotsAndChats() {
        val doc = parseXml(resXmlFile("backup_rules.xml"))
        assertEquals("full-backup-content", doc.documentElement.tagName)
        val exclusions = extractExclusions(doc.documentElement)
        assertTrue(
            "Missing required backup exclusions: ${expectedExclusions - exclusions}",
            exclusions.containsAll(expectedExclusions)
        )
    }

    @Test
    fun dataExtractionRules_excludesSensitivePathsFromCloudAndDeviceTransfer() {
        val doc = parseXml(resXmlFile("data_extraction_rules.xml"))
        assertEquals("data-extraction-rules", doc.documentElement.tagName)

        val cloudNodes = doc.getElementsByTagName("cloud-backup")
        assertEquals(1, cloudNodes.length)
        val cloudExclusions = extractExclusions(cloudNodes.item(0) as Element)
        assertTrue(
            "Missing required cloud-backup exclusions: ${expectedExclusions - cloudExclusions}",
            cloudExclusions.containsAll(expectedExclusions)
        )

        val transferNodes = doc.getElementsByTagName("device-transfer")
        assertEquals(1, transferNodes.length)
        val transferExclusions = extractExclusions(transferNodes.item(0) as Element)
        assertTrue(
            "Missing required device-transfer exclusions: ${expectedExclusions - transferExclusions}",
            transferExclusions.containsAll(expectedExclusions)
        )
        assertEquals(
            "cloud-backup and device-transfer exclusions must match",
            cloudExclusions,
            transferExclusions
        )
    }

    @Test
    fun backupRulesAndDataExtractionRules_keepExactExclusionParity() {
        val backupDoc = parseXml(resXmlFile("backup_rules.xml"))
        val extractDoc = parseXml(resXmlFile("data_extraction_rules.xml"))
        val backupExclusions = extractExclusions(backupDoc.documentElement)
        val cloudExclusions = extractExclusions(extractDoc.getElementsByTagName("cloud-backup").item(0) as Element)
        val transferExclusions = extractExclusions(extractDoc.getElementsByTagName("device-transfer").item(0) as Element)

        assertTrue("backup_rules.xml must exclude h3_videos/", "file:h3_videos/" in backupExclusions)
        assertEquals("backup_rules.xml and cloud-backup must be identical", backupExclusions, cloudExclusions)
        assertEquals("backup_rules.xml and device-transfer must be identical", backupExclusions, transferExclusions)
    }

    @Test
    fun manifest_wiresSecurityConfigsWithoutGlobalCleartextOverride() {
        val doc = parseXml(manifestFile())
        val apps = doc.getElementsByTagName("application")
        assertEquals(1, apps.length)
        val app = apps.item(0) as Element
        val androidNs = "http://schemas.android.com/apk/res/android"
        assertEquals("@xml/network_security_config", app.getAttributeNS(androidNs, "networkSecurityConfig"))
        assertEquals("@xml/backup_rules", app.getAttributeNS(androidNs, "fullBackupContent"))
        assertEquals("@xml/data_extraction_rules", app.getAttributeNS(androidNs, "dataExtractionRules"))
        val usesCleartext = app.getAttributeNS(androidNs, "usesCleartextTraffic")
        assertNotNull(usesCleartext)
        assertFalse(
            "Manifest must not enable global usesCleartextTraffic",
            usesCleartext.equals("true", ignoreCase = true)
        )
    }
}
