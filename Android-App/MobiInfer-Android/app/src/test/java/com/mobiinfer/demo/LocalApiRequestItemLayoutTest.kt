package com.mobiinfer.demo

import java.io.File
import javax.xml.parsers.DocumentBuilderFactory
import kotlin.math.pow
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.w3c.dom.Element

class LocalApiRequestItemLayoutTest {
    private val res = listOf(File("src/main/res"), File("app/src/main/res"))
        .first { it.isDirectory }

    private val document = DocumentBuilderFactory.newInstance().apply {
        setFeature("http://apache.org/xml/features/disallow-doctype-decl", true)
    }.newDocumentBuilder().parse(File(res, "layout/item_local_api_request.xml"))

    private fun textView(id: String): Element = document.getElementsByTagName("TextView")
        .let { nodes ->
            List(nodes.length) { nodes.item(it) as Element }
                .single { it.getAttribute("android:id") == "@+id/$id" }
        }

    private fun attribute(element: Element, name: String): String =
        element.getAttribute("android:$name")

    @Test
    fun requestRowReservesTouchTargetAndKeepsNarrowRowWidthDistributed() {
        assertEquals("48dp", attribute(document.documentElement, "minHeight"))

        val route = textView("tv_req_route")
        assertEquals("0dp", attribute(route, "layout_width"))
        assertEquals("1", attribute(route, "layout_weight"))

        val client = textView("tv_req_client")
        assertEquals("wrap_content", attribute(client, "layout_width"))
        assertEquals("160dp", attribute(client, "maxWidth"))
    }

    @Test
    fun longRouteAndClientAddressUseEndEllipsisAcrossTwoLines() {
        for (id in listOf("tv_req_route", "tv_req_metrics", "tv_req_client")) {
            val view = textView(id)
            assertEquals("2", attribute(view, "maxLines"))
            assertEquals("end", attribute(view, "ellipsize"))
            assertEquals("simple", attribute(view, "breakStrategy"))
            assertEquals("none", attribute(view, "hyphenationFrequency"))
            assertEquals("wrap_content", attribute(view, "layout_height"))
        }

        assertTrue(textView("tv_req_route").getAttribute("tools:text").contains("?model="))
        assertTrue(textView("tv_req_client").getAttribute("tools:text").contains("2001:db8"))
    }

    @Test
    fun requestFieldsRemainIndividuallyAccessibleAtLargeFontScale() {
        for (id in listOf("tv_req_time", "tv_req_status", "tv_req_route", "tv_req_metrics", "tv_req_client")) {
            val view = textView(id)
            assertEquals("yes", attribute(view, "importantForAccessibility"))
        }
        assertEquals("48dp", attribute(textView("tv_req_time"), "minWidth"))
        assertEquals("40dp", attribute(textView("tv_req_status"), "minWidth"))
    }

    @Test
    fun requestTextRolesMeetAaContrastOnBothMonitorSurfaces() {
        val day = colors("values")
        val night = colors("values-night")
        for (palette in listOf(day, night)) {
            assertTrue(
                "secondary text against monitor card surface",
                contrast(palette.getValue("settings_text_secondary"), palette.getValue("settings_card_surface")) >= 4.5,
            )
            for ((foreground, background) in listOf(
                "monitor_badge_ok_text" to "monitor_badge_ok_bg",
                "monitor_badge_warn_text" to "monitor_badge_warn_bg",
                "monitor_badge_err_text" to "monitor_badge_err_bg",
            )) {
                assertTrue(
                    "$foreground against $background",
                    contrast(palette.getValue(foreground), palette.getValue(background)) >= 4.5,
                )
            }
        }
    }

    private fun colors(bucket: String): Map<String, String> =
        DocumentBuilderFactory.newInstance().newDocumentBuilder()
            .parse(File(res, "$bucket/colors.xml"))
            .getElementsByTagName("color")
            .let { nodes ->
                List(nodes.length) { nodes.item(it) as Element }
                    .associate { it.getAttribute("name") to it.textContent.trim() }
            }

    private fun contrast(foreground: String, background: String): Double {
        val foregroundLuminance = luminance(foreground)
        val backgroundLuminance = luminance(background)
        return (maxOf(foregroundLuminance, backgroundLuminance) + 0.05) /
            (minOf(foregroundLuminance, backgroundLuminance) + 0.05)
    }

    private fun luminance(raw: String): Double {
        val rgb = raw.removePrefix("#").takeLast(6)
        val channels = rgb.chunked(2).map {
            val value = it.toInt(16) / 255.0
            if (value <= 0.04045) value / 12.92 else ((value + 0.055) / 1.055).pow(2.4)
        }
        return 0.2126 * channels[0] + 0.7152 * channels[1] + 0.0722 * channels[2]
    }
}
