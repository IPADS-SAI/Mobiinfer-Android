package com.mobiinfer.demo

import android.app.ApplicationExitInfo
import android.content.SharedPreferences
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File

class CrashReportStoreTest {

    private class InMemorySharedPreferences : SharedPreferences {
        private val map = LinkedHashMap<String, Any?>()
        override fun getAll(): MutableMap<String, *> = HashMap(map)
        override fun getString(key: String?, defValue: String?): String? = (map[key] as? String) ?: defValue
        @Suppress("UNCHECKED_CAST")
        override fun getStringSet(key: String?, defValues: MutableSet<String>?): MutableSet<String>? =
            (map[key] as? Set<String>)?.toMutableSet() ?: defValues
        override fun getInt(key: String?, defValue: Int): Int = (map[key] as? Int) ?: defValue
        override fun getLong(key: String?, defValue: Long): Long = (map[key] as? Long) ?: defValue
        override fun getFloat(key: String?, defValue: Float): Float = (map[key] as? Float) ?: defValue
        override fun getBoolean(key: String?, defValue: Boolean): Boolean = (map[key] as? Boolean) ?: defValue
        override fun contains(key: String?): Boolean = map.containsKey(key)
        override fun registerOnSharedPreferenceChangeListener(listener: SharedPreferences.OnSharedPreferenceChangeListener?) = Unit
        override fun unregisterOnSharedPreferenceChangeListener(listener: SharedPreferences.OnSharedPreferenceChangeListener?) = Unit
        override fun edit(): SharedPreferences.Editor = object : SharedPreferences.Editor {
            private val pending = LinkedHashMap<String, Any?>()
            private val removals = LinkedHashSet<String>()
            private var clearAll = false
            override fun putString(key: String?, value: String?) = apply { if (key != null) pending[key] = value }
            override fun putStringSet(key: String?, values: MutableSet<String>?) = apply { if (key != null) pending[key] = values?.toSet() }
            override fun putInt(key: String?, value: Int) = apply { if (key != null) pending[key] = value }
            override fun putLong(key: String?, value: Long) = apply { if (key != null) pending[key] = value }
            override fun putFloat(key: String?, value: Float) = apply { if (key != null) pending[key] = value }
            override fun putBoolean(key: String?, value: Boolean) = apply { if (key != null) pending[key] = value }
            override fun remove(key: String?) = apply { if (key != null) removals.add(key) }
            override fun clear() = apply { clearAll = true }
            override fun commit(): Boolean { apply(); return true }
            override fun apply() {
                if (clearAll) map.clear()
                removals.forEach { map.remove(it) }
                map.putAll(pending)
            }
        }
    }

    @get:Rule
    val tempDir = TemporaryFolder()

    private fun sampleMeta() = CrashReportStore.DeviceMetadata(
        appVersion = "0.5.9",
        versionCode = 27L,
        androidRelease = "16",
        sdkInt = 36,
        deviceManufacturer = "TestOEM",
        deviceModel = "TestPhone",
        socModel = "SM8975",
        abi = "arm64-v8a",
        firmware = "TEST_BUILD_1",
        kernel = "6.6.0",
    )

    @Test
    fun legacyParserMarkerCannotBeLostWhenTakingLogTail() {
        val report = CrashReportStore.recordUncaughtException(
            crashDir = File(tempDir.root, "crash_reports"),
            meta = sampleMeta(),
            threadName = "main",
            throwable = IllegalStateException("synthetic"),
            criticalLogTail = "Failed to parse input at pos 7: " + "x".repeat(40_000) + "\nsecret-tail",
            nowMs = 1_700_000_000_000L,
        )
        assertFalse(report.reportText.contains("secret-tail"))
        assertTrue(report.reportText.contains("pos 7 [REDACTED]"))
    }

    @Test
    fun uncaughtExceptionPersistsSanitizedReportAndClearsOnDismiss() {
        val crashDir = File(tempDir.root, "crash_reports")
        val prefs = InMemorySharedPreferences()
        val boom = IllegalStateException(
            "failed at /data/user/0/com.mobiinfer.demo/files/model.gguf Authorization: Bearer secret-tok-123 from 203.0.113.42"
        )

        val recorded = CrashReportStore.recordUncaughtException(
            crashDir = crashDir,
            meta = sampleMeta(),
            threadName = "main",
            throwable = boom,
            criticalLogTail = "12-21 15:00:00 [llama] loading model",
            nowMs = 1_700_000_000_000L,
        )

        assertEquals(CrashReportStore.TYPE_UNCAUGHT_EXCEPTION, recorded.crashType)
        assertFalse(recorded.reportText.contains("secret-tok-123"))
        assertFalse(recorded.reportText.contains("203.0.113.42"))
        assertFalse(recorded.reportText.contains("/data/user/0/"))
        assertTrue(recorded.reportText.contains("IllegalStateException"))

        // Second launch detects the persisted report.
        val detected = CrashReportStore.detectPendingCrash(
            crashDir = crashDir,
            prefs = prefs,
            meta = sampleMeta(),
        )
        assertNotNull(detected)
        assertEquals(recorded.clientReportId, detected!!.clientReportId)
        assertEquals(recorded.summary, detected.summary)

        // Dismissing clears the pending file and advances the handled timestamp.
        CrashReportStore.markHandled(crashDir, prefs, detected)
        assertNull(
            CrashReportStore.detectPendingCrash(
                crashDir = crashDir,
                prefs = prefs,
                meta = sampleMeta(),
            )
        )
    }

    @Test
    fun historicalNativeCrashDetectedOnceAndIgnoresNormalExits() {
        val crashDir = File(tempDir.root, "crash_reports")
        val prefs = InMemorySharedPreferences()

        // Normal user-requested exit must not trigger a prompt.
        val normalExit = CrashReportStore.HistoricalExitSample(
            reason = ApplicationExitInfo.REASON_USER_REQUESTED,
            status = 0,
            timestampMs = 1000L,
            importance = 100,
            pssKb = 1024,
            rssKb = 2048,
            description = "user swipe",
            traceText = null,
        )
        assertNull(
            CrashReportStore.detectPendingCrash(
                crashDir = crashDir,
                prefs = prefs,
                meta = sampleMeta(),
                latestExit = normalExit,
            )
        )

        // Native SIGABRT exit triggers once.
        val nativeCrash = CrashReportStore.HistoricalExitSample(
            reason = ApplicationExitInfo.REASON_CRASH_NATIVE,
            status = 6,
            timestampMs = 2000L,
            importance = 100,
            pssKb = 50_000,
            rssKb = 80_000,
            description = "Abort message: scudo invalid chunk in libcdsprpc.so",
            traceText = "backtrace #00 /vendor/lib64/libcdsprpc.so",
        )
        val detected = CrashReportStore.detectPendingCrash(
            crashDir = crashDir,
            prefs = prefs,
            meta = sampleMeta(),
            latestExit = nativeCrash,
        )
        assertNotNull(detected)
        assertEquals(CrashReportStore.TYPE_NATIVE_EXIT, detected!!.crashType)
        assertTrue(detected.summary.contains("CRASH_NATIVE"))
        assertTrue(detected.reportText.contains("libcdsprpc.so"))

        // Once handled, the same historical exit is never prompted again.
        CrashReportStore.markHandled(crashDir, prefs, detected)
        assertNull(
            CrashReportStore.detectPendingCrash(
                crashDir = crashDir,
                prefs = prefs,
                meta = sampleMeta(),
                latestExit = nativeCrash,
            )
        )
    }

    @Test
    fun interruptedHtpProbeMarkerDetectedAndHandledCleanly() {
        val crashDir = File(tempDir.root, "crash_reports")
        val prefs = InMemorySharedPreferences()
        val probeFile = File(tempDir.root, "htp-probe.pending").apply {
            writeText("HTP0 probe begin sessions=1\nhtp-probe open absolute domain=3 arch=v81 begin\n")
            setLastModified(5_000L)
        }

        val detected = CrashReportStore.detectPendingCrash(
            crashDir = crashDir,
            prefs = prefs,
            meta = sampleMeta(),
            htpProbePendingFile = probeFile,
        )
        assertNotNull(detected)
        assertEquals(CrashReportStore.TYPE_HTP_PROBE_CRASH, detected!!.crashType)
        assertTrue(detected.reportText.contains("arch=v81 begin"))

        // After handling, the same probe timestamp does not re-prompt.
        CrashReportStore.markHandled(crashDir, prefs, detected, nowMs = 6_000L)
        assertNull(
            CrashReportStore.detectPendingCrash(
                crashDir = crashDir,
                prefs = prefs,
                meta = sampleMeta(),
                htpProbePendingFile = probeFile,
            )
        )
    }

    @Test
    fun backgroundSigkillIgnoredAndUncaughtExceptionDoesNotDoublePrompt() {
        val crashDir = File(tempDir.root, "crash_reports")
        val prefs = InMemorySharedPreferences()

        // Routine OEM cached/background SIGKILL (status=9, importance=400) must not prompt.
        val cachedSigkill = CrashReportStore.HistoricalExitSample(
            reason = ApplicationExitInfo.REASON_SIGNALED,
            status = 9,
            timestampMs = 10_000L,
            importance = 400,
            pssKb = 10_000,
            rssKb = 20_000,
            description = "cached kill",
            traceText = null,
        )
        assertNull(
            CrashReportStore.detectPendingCrash(
                crashDir = crashDir,
                prefs = prefs,
                meta = sampleMeta(),
                latestExit = cachedSigkill,
            )
        )

        // Uncaught exception recorded at t=20_000, OS records REASON_CRASH at t=20_150.
        val recorded = CrashReportStore.recordUncaughtException(
            crashDir = crashDir,
            meta = sampleMeta(),
            threadName = "main",
            throwable = RuntimeException("boom"),
            nowMs = 20_000L,
        )
        val osCrashExit = CrashReportStore.HistoricalExitSample(
            reason = ApplicationExitInfo.REASON_CRASH,
            status = 0,
            timestampMs = 20_150L,
            importance = 100,
            pssKb = 20_000,
            rssKb = 30_000,
            description = "uncaught exception",
            traceText = null,
        )
        // Launch 2 handles the uncaught exception at t=25_000.
        CrashReportStore.markHandled(crashDir, prefs, recorded, nowMs = 25_000L)
        // Launch 3 must NOT re-prompt for osCrashExit (t=20_150 <= 25_000).
        assertNull(
            CrashReportStore.detectPendingCrash(
                crashDir = crashDir,
                prefs = prefs,
                meta = sampleMeta(),
                latestExit = osCrashExit,
            )
        )
    }
}
