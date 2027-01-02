package com.mobiinfer.demo

import android.os.Build
import android.provider.Settings
import java.io.File
import javax.xml.parsers.DocumentBuilderFactory
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import org.w3c.dom.Element

class BatteryOptimizationHelperTest {

    @Test
    fun preMarshmallowAlwaysTreatedAsIgnoringBatteryOptimizations() {
        var queried = false
        assertTrue(
            BatteryOptimizationHelper.isIgnoringBatteryOptimizations(
                sdkInt = Build.VERSION_CODES.LOLLIPOP_MR1,
                queryIgnoring = {
                    queried = true
                    false
                },
            )
        )
        assertFalse(queried)
    }

    @Test
    fun api23PlusQueriesPowerManagerAndFallsBackFalseOnException() {
        assertTrue(
            BatteryOptimizationHelper.isIgnoringBatteryOptimizations(
                sdkInt = Build.VERSION_CODES.M,
                queryIgnoring = { true },
            )
        )
        assertFalse(
            BatteryOptimizationHelper.isIgnoringBatteryOptimizations(
                sdkInt = Build.VERSION_CODES.UPSIDE_DOWN_CAKE,
                queryIgnoring = { false },
            )
        )
        assertFalse(
            BatteryOptimizationHelper.isIgnoringBatteryOptimizations(
                sdkInt = Build.VERSION_CODES.UPSIDE_DOWN_CAKE,
                queryIgnoring = { throw SecurityException("OEM restriction") },
            )
        )
    }

    @Test
    fun mapsStatusStringResourceCleanly() {
        assertEquals(
            R.string.battery_optimization_status_unrestricted,
            BatteryOptimizationHelper.statusTextRes(isIgnoring = true),
        )
        assertEquals(
            R.string.battery_optimization_status_restricted,
            BatteryOptimizationHelper.statusTextRes(isIgnoring = false),
        )
    }

    @Test
    fun candidateIntentSpecsOrderAndNewTaskFlag() {
        val fromActivity = BatteryOptimizationHelper.candidateIntentSpecs(
            packageName = "com.mobiinfer.demo",
            isActivityContext = true,
        )
        assertEquals(2, fromActivity.size)
        assertEquals(
            BatteryOptimizationHelper.IntentSpec(
                action = Settings.ACTION_IGNORE_BATTERY_OPTIMIZATION_SETTINGS,
                dataUri = null,
                needsNewTaskFlag = false,
            ),
            fromActivity[0],
        )
        assertEquals(
            BatteryOptimizationHelper.IntentSpec(
                action = Settings.ACTION_APPLICATION_DETAILS_SETTINGS,
                dataUri = "package:com.mobiinfer.demo",
                needsNewTaskFlag = false,
            ),
            fromActivity[1],
        )

        val fromAppContext = BatteryOptimizationHelper.candidateIntentSpecs(
            packageName = "com.mobiinfer.demo",
            isActivityContext = false,
        )
        assertTrue(fromAppContext.all { it.needsNewTaskFlag })

        // Blank package omits malformed package: URI fallback.
        val blankPkg = BatteryOptimizationHelper.candidateIntentSpecs(
            packageName = "   ",
            isActivityContext = true,
        )
        assertEquals(1, blankPkg.size)
        assertEquals(Settings.ACTION_IGNORE_BATTERY_OPTIMIZATION_SETTINGS, blankPkg[0].action)
    }

    @Test
    fun openSettingsWithFallbackHandlesPrimaryFallbackAndUnavailable() {
        val attempted = mutableListOf<String>()
        val primaryOutcome = BatteryOptimizationHelper.openSettingsWithFallback(
            packageName = "com.mobiinfer.demo",
            isActivityContext = true,
            canResolve = { true },
            launch = { spec -> attempted += spec.action },
        )
        assertEquals(BatteryOptimizationHelper.OpenOutcome.OPENED_BATTERY_SETTINGS, primaryOutcome)
        assertEquals(listOf(Settings.ACTION_IGNORE_BATTERY_OPTIMIZATION_SETTINGS), attempted)

        // Primary unresolved -> falls back to app details.
        attempted.clear()
        val unresolvedOutcome = BatteryOptimizationHelper.openSettingsWithFallback(
            packageName = "com.mobiinfer.demo",
            isActivityContext = false,
            canResolve = { spec -> spec.action == Settings.ACTION_APPLICATION_DETAILS_SETTINGS },
            launch = { spec ->
                assertTrue(spec.needsNewTaskFlag)
                assertEquals("package:com.mobiinfer.demo", spec.dataUri)
                attempted += spec.action
            },
        )
        assertEquals(BatteryOptimizationHelper.OpenOutcome.OPENED_APP_DETAILS, unresolvedOutcome)
        assertEquals(listOf(Settings.ACTION_APPLICATION_DETAILS_SETTINGS), attempted)

        // Primary throws when launching -> falls back to app details.
        attempted.clear()
        val throwFallbackOutcome = BatteryOptimizationHelper.openSettingsWithFallback(
            packageName = "com.mobiinfer.demo",
            isActivityContext = true,
            canResolve = null,
            launch = { spec ->
                attempted += spec.action
                if (spec.action == Settings.ACTION_IGNORE_BATTERY_OPTIMIZATION_SETTINGS) {
                    throw IllegalStateException("no battery opt screen")
                }
            },
        )
        assertEquals(BatteryOptimizationHelper.OpenOutcome.OPENED_APP_DETAILS, throwFallbackOutcome)
        assertEquals(
            listOf(
                Settings.ACTION_IGNORE_BATTERY_OPTIMIZATION_SETTINGS,
                Settings.ACTION_APPLICATION_DETAILS_SETTINGS,
            ),
            attempted,
        )

        // Both fail -> UNAVAILABLE, no crash.
        val unavailableOutcome = BatteryOptimizationHelper.openSettingsWithFallback(
            packageName = "com.mobiinfer.demo",
            isActivityContext = true,
            canResolve = null,
            launch = { throw SecurityException("headless") },
        )
        assertEquals(BatteryOptimizationHelper.OpenOutcome.UNAVAILABLE, unavailableOutcome)
    }

    @Test
    fun manifestDoesNotRequestRestrictedIgnoreBatteryOptimizationsPermission() {
        val manifest = listOf(
            File("src/main/AndroidManifest.xml"),
            File("app/src/main/AndroidManifest.xml"),
            File("Android-App/MobiInfer-Android/app/src/main/AndroidManifest.xml"),
        ).first(File::isFile)
        val doc = DocumentBuilderFactory.newInstance().apply {
            isNamespaceAware = true
            setFeature("http://apache.org/xml/features/disallow-doctype-decl", true)
        }.newDocumentBuilder().parse(manifest)
        val androidNs = "http://schemas.android.com/apk/res/android"
        val nodes = doc.getElementsByTagName("uses-permission")
        val permissions = (0 until nodes.length).map { (nodes.item(it) as Element).getAttributeNS(androidNs, "name") }
        assertTrue(permissions.contains("android.permission.WAKE_LOCK"))
        assertFalse(permissions.contains("android.permission.REQUEST_IGNORE_BATTERY_OPTIMIZATIONS"))
    }

    @Test
    fun batteryOptimizationStringsExistInAllLocales() {
        val resDir = listOf(
            File("src/main/res"),
            File("app/src/main/res"),
            File("Android-App/MobiInfer-Android/app/src/main/res"),
        ).first(File::isDirectory)
        val requiredKeys = setOf(
            "battery_optimization_title",
            "battery_optimization_status_unrestricted",
            "battery_optimization_status_restricted",
            "battery_optimization_open_failed",
        )
        val locales = listOf("values", "values-zh", "values-b+zh+Hant", "values-de")
        val dbf = DocumentBuilderFactory.newInstance().apply {
            setFeature("http://apache.org/xml/features/disallow-doctype-decl", true)
        }
        for (locale in locales) {
            val stringsFile = File(resDir, "$locale/strings.xml")
            assertTrue("Missing ${stringsFile.path}", stringsFile.isFile)
            val nodes = dbf.newDocumentBuilder().parse(stringsFile).getElementsByTagName("string")
            val entries = (0 until nodes.length).associate { idx ->
                val el = nodes.item(idx) as Element
                el.getAttribute("name") to el.textContent.trim()
            }
            for (key in requiredKeys) {
                val value = entries[key]
                assertTrue("Missing or blank `$key` in $locale/strings.xml", !value.isNullOrBlank())
            }
        }
    }
}
