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

    @Test
    fun apkSigningCertDigestAndBuildCommitHeaderSanitizeAndRoundTrip() {
        val certA = "official-release-cert-der-bytes".toByteArray(Charsets.UTF_8)
        val certB = "secondary-signer-der-bytes".toByteArray(Charsets.UTF_8)
        val digestA = CrashReportStore.computeSigningCertSha256Short(listOf(certA))
        val digestB = CrashReportStore.computeSigningCertSha256Short(listOf(certB))
        assertEquals(CrashReportStore.SIGNING_CERT_SHORT_HEX_LEN, digestA.length)
        assertTrue(digestA.matches(Regex("^[0-9a-f]{16}$")))
        assertFalse("digest must not contain colons (prevents IPv6 redaction)", digestA.contains(':'))

        // Multi-signer order is deterministic and deduplicated.
        val multi1 = CrashReportStore.computeSigningCertSha256Short(listOf(certB, certA, certB))
        val multi2 = CrashReportStore.computeSigningCertSha256Short(listOf(certA, certB))
        assertEquals(multi1, multi2)
        assertEquals(listOf(digestA, digestB).sorted().joinToString(","), multi1)
        assertEquals("unknown", CrashReportStore.computeSigningCertSha256Short(emptyList()))
        assertEquals("unknown", CrashReportStore.computeSigningCertSha256Short(listOf(ByteArray(0))))

        // Strict allowlist sanitization rejects free-form / private text.
        assertEquals("63e616fa1bdf", CrashReportStore.sanitizeGitCommit("  63E616FA1BDF75D16755  "))
        assertEquals("unknown", CrashReportStore.sanitizeGitCommit("63e616fa /data/user/0/secret"))
        assertEquals("unknown", CrashReportStore.sanitizeGitCommit("Bearer secret-token"))
        assertEquals("aabbccddeeff0011", CrashReportStore.sanitizeSigningCertSha256Short("AA:BB:CC:DD:EE:FF:00:11"))
        assertEquals("unknown", CrashReportStore.sanitizeSigningCertSha256Short("aabbccddeeff0011/data/user/0/secret"))
        assertEquals("unknown", CrashReportStore.sanitizeSigningCertSha256Short("not-hex-at-all"))

        // Official vs unofficial vs unpinned classification.
        assertEquals("official", CrashReportStore.resolveBuildSignatureStatus(digestA, digestA))
        assertEquals("unofficial", CrashReportStore.resolveBuildSignatureStatus(digestB, digestA))
        assertEquals("unpinned", CrashReportStore.resolveBuildSignatureStatus(digestA, ""))
        assertEquals("unknown", CrashReportStore.resolveBuildSignatureStatus("unknown", digestA))

        // Header contains Build Commit + APK Signing Cert and survives full diagnostic sanitization.
        val officialMeta = sampleMeta().copy(
            buildCommit = "63e616fa1bdf75d1",
            apkSigningCertSha256 = digestA,
            officialSigningCertSha256 = digestA,
        )
        val report = CrashReportStore.recordUncaughtException(
            crashDir = File(tempDir.root, "crash_reports_official"),
            meta = officialMeta,
            threadName = "main",
            throwable = IllegalStateException("synthetic"),
            nowMs = 1_700_000_000_000L,
        )
        assertEquals("63e616fa1bdf", report.buildCommit)
        assertEquals(digestA, report.apkSigningCertSha256)
        assertTrue(report.reportText.contains("- Build Commit: 63e616fa1bdf"))
        assertTrue(report.reportText.contains("- APK Signing Cert (SHA-256): $digestA (official)"))
        assertFalse(report.reportText.contains("<redacted-ip>"))

        // Third-party repackaged APK tagged as unofficial.
        val unofficialMeta = officialMeta.copy(apkSigningCertSha256 = digestB)
        val unofficialReport = CrashReportStore.recordUncaughtException(
            crashDir = File(tempDir.root, "crash_reports_unofficial"),
            meta = unofficialMeta,
            threadName = "main",
            throwable = VerifyError("repackaged"),
            nowMs = 1_700_000_001_000L,
        )
        assertTrue(unofficialReport.reportText.contains("- APK Signing Cert (SHA-256): $digestB (unofficial)"))

        // Serialization / deserialization round-trips provenance fields cleanly.
        val json = CrashReportStore.serializePending(report)
        assertTrue(json.contains("\"build_commit\":\"63e616fa1bdf\""))
        assertTrue(json.contains("\"apk_signing_cert_sha256\":\"$digestA\""))
        val roundTripped = CrashReportStore.deserializePending(json)
        assertNotNull(roundTripped)
        assertEquals("63e616fa1bdf", roundTripped!!.buildCommit)
        assertEquals(digestA, roundTripped.apkSigningCertSha256)

        // Legacy persisted JSON without new fields deserializes cleanly with "unknown" defaults,
        // and tampered non-hex fields are rejected back to "unknown".
        val legacyJson = """{"client_report_id":"id1","crash_type":"native_exit","exit_timestamp_ms":1,"app_version":"0.5.11","version_code":29,"android_release":"16","sdk_int":36,"device_manufacturer":"OEM","device_model":"M","soc_model":"SM8750","abi":"arm64-v8a","summary":"s","report_text":"body"}"""
        val legacyParsed = CrashReportStore.deserializePending(legacyJson)
        assertNotNull(legacyParsed)
        assertEquals("unknown", legacyParsed!!.buildCommit)
        assertEquals("unknown", legacyParsed.apkSigningCertSha256)

        val tamperedJson = """{"client_report_id":"id2","crash_type":"native_exit","exit_timestamp_ms":1,"app_version":"0.5.12","version_code":30,"build_commit":"bad /home/user","apk_signing_cert_sha256":"Bearer leaked","android_release":"16","sdk_int":36,"device_manufacturer":"OEM","device_model":"M","soc_model":"SM8750","abi":"arm64-v8a","summary":"s","report_text":"body"}"""
        val tamperedParsed = CrashReportStore.deserializePending(tamperedJson)
        assertNotNull(tamperedParsed)
        assertEquals("unknown", tamperedParsed!!.buildCommit)
        assertEquals("unknown", tamperedParsed.apkSigningCertSha256)
    }
}
