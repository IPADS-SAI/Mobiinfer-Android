package com.mobiinfer.demo

import java.io.File
import javax.xml.parsers.DocumentBuilderFactory
import kotlin.math.pow
import org.junit.Assert.assertTrue
import org.junit.Test
import org.w3c.dom.Element

class SettingsResourcesTest {
    private val res = listOf(File("src/main/res"), File("app/src/main/res")).first { it.isDirectory }

    private fun elements(path: String, tag: String): List<Element> {
        val nodes = DocumentBuilderFactory.newInstance().apply {
            setFeature("http://apache.org/xml/features/disallow-doctype-decl", true)
        }.newDocumentBuilder().parse(File(res, path)).getElementsByTagName(tag)
        return List(nodes.length) { nodes.item(it) as Element }
    }

    private fun colors(bucket: String) = elements("$bucket/colors.xml", "color")
        .associate { it.getAttribute("name") to it.textContent.trim() }

    private fun luminance(raw: String): Double {
        val rgb = raw.removePrefix("#")
        require(rgb.length == 6 || rgb.length == 8 && rgb.startsWith("FF")) { raw }
        val (r, g, b) = rgb.takeLast(6).chunked(2).map {
            val v = it.toInt(16) / 255.0
            if (v <= 0.04045) v / 12.92 else ((v + 0.055) / 1.055).pow(2.4)
        }
        return 0.2126 * r + 0.7152 * g + 0.0722 * b
    }

    @Test
    fun unselectedModelRadioIsVisibleOnEveryCardSurface() {
        val stroke = elements("drawable/ic_radio_off.xml", "path").single().getAttribute("android:strokeColor")
        val day = colors("values")
        for (palette in listOf(day, day + colors("values-night"))) {
            val foreground = luminance(palette.getValue(stroke.removePrefix("@color/")))
            for (name in listOf("settings_card_surface", "settings_card_ready_surface", "settings_warning_surface")) {
                val background = luminance(palette.getValue(name))
                val ratio = (maxOf(foreground, background) + 0.05) / (minOf(foreground, background) + 0.05)
                assertTrue("$stroke against $name ${palette.getValue(name)} gives $ratio", ratio >= 3.0)
            }
        }
    }

    @Test
    fun mcpEndpointUsesSupportedEllipsisForItsLineCount() {
        val url = elements("layout/item_mcp_server.xml", "TextView")
            .single { it.getAttribute("android:id") == "@+id/tv_mcp_server_url" }
        val lines = url.getAttribute("android:maxLines").toInt()
        val mode = url.getAttribute("android:ellipsize")
        assertTrue("$lines lines with $mode ellipsis", mode == "end" || (lines == 1 && mode == "middle"))
    }
}
