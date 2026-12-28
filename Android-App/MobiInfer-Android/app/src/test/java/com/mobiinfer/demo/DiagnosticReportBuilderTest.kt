package com.mobiinfer.demo

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File

class DiagnosticReportBuilderTest {

    @get:Rule
    val tempDir = TemporaryFolder()

    private val gib = 1024L * 1024L * 1024L

    private fun sampleSnapshot() = DiagnosticReportBuilder.DiagnosticSnapshot(
        appVersionName = "0.5.7",
        appVersionCode = 25L,
        androidRelease = "16",
        sdkInt = 36,
        deviceManufacturer = "TestOEM",
        deviceModel = "PhoneX",
        socName = "SM8750",
        primaryAbi = "arm64-v8a",
        totalRamBytes = 12L * gib,
        availRamBytes = 6L * gib,
        runtimeBackend = "Hexagon NPU (v79)",
        activeModelId = "qwen4-35b-a3b",
        activeModelName = "Qwen4-35B-A3B (Q3_K Compact, NPU)",
        modelLoaded = true,
        contextSizeTokens = 32_768,
        maxContextSizeTokens = 131_072,
        speculativeMode = "DFlash2",
        elasticResizeEnabled = true,
        kvSnapshotEnabled = true,
        kvSnapshotEntryCount = 2,
        kvSnapshotTotalBytes = 420L * 1024L * 1024L,
        kvSnapshotMaxBytes = ModelPrefsStore.DEFAULT_KV_SNAPSHOT_MAX_BYTES,
        thermalStatus = "Normal",
        localApiRunning = true,
        localApiLanEnabled = false,
        generatedAt = "2026-12-17 11:30"
    )

    @Test
    fun redactsLocalPathsUrisNonLoopbackIpsAndSecretsWhilePreservingLoopback() {
        val syntheticUnixPath = listOf("", "home", "example", "project", "file.kt").joinToString("/")
        val syntheticWinPath = listOf("C:", "Users", "example", "doc.docx").joinToString("\\")
        val raw = """
            Loading /data/user/0/com.mobiinfer.demo/files/models/qwen4/model.gguf
            Cache /data/data/com.mobiinfer.demo/cache/kv.bin
            Doc /storage/emulated/0/Download/secret.pdf and /sdcard/Notes/private.txt
            Host $syntheticUnixPath and $syntheticWinPath
            Shared content://com.android.providers.downloads.documents/document/42 and file:///sdcard/a.png
            LAN endpoint http://192.0.2.42:8080/v1 and 198.51.100.7 and 203.0.113.9
            Loopback http://127.0.0.1:8080/v1 bind=0.0.0.0
            Authorization: Bearer secret-token-999 api_key=my_secret_key sk-abcdefgh12345678
        """.trimIndent()

        val clean = DiagnosticReportBuilder.sanitizeDiagnosticText(raw)

        assertFalse("Must redact /data/user path", clean.contains("/data/user/0"))
        assertFalse("Must redact /data/data path", clean.contains("/data/data/"))
        assertFalse("Must redact /storage/emulated path", clean.contains("/storage/emulated"))
        assertFalse("Must redact /sdcard path", clean.contains("/sdcard/"))
        assertFalse("Must redact unix user path", clean.contains(syntheticUnixPath))
        assertFalse("Must redact Windows path", clean.contains(syntheticWinPath))
        assertFalse("Must redact content:// URI", clean.contains("content://"))
        assertFalse("Must redact file:// URI", clean.contains("file://"))
        assertFalse("Must redact non-loopback IPv4", clean.contains("192.0.2.42"))
        assertFalse("Must redact non-loopback IPv4", clean.contains("198.51.100.7"))
        assertFalse("Must redact non-loopback IPv4", clean.contains("203.0.113.9"))
        assertFalse("Must redact Bearer token", clean.contains("secret-token-999"))
        assertFalse("Must redact api_key", clean.contains("my_secret_key"))
        assertFalse("Must redact sk- token", clean.contains("sk-abcdefgh12345678"))

        assertTrue("Must preserve 127.0.0.1 loopback", clean.contains("127.0.0.1"))
        assertTrue("Must preserve 0.0.0.0 bind indicator", clean.contains("0.0.0.0"))
        assertTrue(clean.contains("<redacted-path>"))
        assertTrue(clean.contains("<redacted-uri>"))
        assertTrue(clean.contains("<redacted-ip>"))
        assertTrue(clean.contains("[REDACTED]"))
    }

    @Test
    fun buildsStructuredReportWithDeviceModelKvStatsAndEmptyLogFallback() {
        val report = DiagnosticReportBuilder.buildReport(
            snapshot = sampleSnapshot(),
            recentLogs = "   \n  "
        )

        assertTrue(report.contains("# MobiInfer Diagnostic Report"))
        assertTrue(report.contains("0.5.7 (code 25)"))
        assertTrue(report.contains("16 (API 36)"))
        assertTrue(report.contains("TestOEM PhoneX"))
        assertTrue(report.contains("SM8750 / arm64-v8a"))
        assertTrue(report.contains("12 GB tier (6.0 GB available / 12.0 GB total)"))
        assertTrue(report.contains("Hexagon NPU (v79)"))
        assertTrue(report.contains("Qwen4-35B-A3B (Q3_K Compact, NPU) (`qwen4-35b-a3b`, loaded)"))
        assertTrue(report.contains("32768 / max 131072 tokens"))
        assertTrue(report.contains("DFlash2"))
        assertTrue(report.contains("KV Snapshot Store: Enabled (2 sessions, 420 MB / 2.5 GB)"))
        assertTrue(report.contains("Thermal Status: Normal"))
        assertTrue(report.contains("Local API: Running (127.0.0.1 loopback)"))
        assertTrue(report.contains("(no runtime logs captured)"))
        assertFalse(report.contains("## Recent Request Diagnostics"))

        val withRequestDiag = DiagnosticReportBuilder.buildReport(
            snapshot = sampleSnapshot().copy(
                recentRequestDiagnostics = listOf(
                    "[request] seq=2 path=server_first outcome=ok prompt_tokens=4096 cached_tokens=4095 eval_tokens=1 prefill_ms=225.0",
                    "[kv-snapshot] seq=2 enabled=1 propagated=1 store=session_disk restore=skip_ram_covered /data/user/0/com.mobiinfer.demo/secret",
                )
            ),
            recentLogs = "11:30:00.000 [request] seq=2 ok"
        )
        assertTrue(withRequestDiag.contains("## Recent Request Diagnostics"))
        assertTrue(withRequestDiag.contains("prompt_tokens=4096 cached_tokens=4095 eval_tokens=1"))
        assertFalse("Request diagnostics section must sanitize paths", withRequestDiag.contains("/data/user/0"))
        assertTrue(withRequestDiag.contains("<redacted-path>"))
    }

    @Test
    fun truncatesHugeLogsSafelyAndFormatsRamTiersAndFilenames() {
        val hugeLogs = "L".repeat(20_000)
        val report = DiagnosticReportBuilder.buildReport(
            snapshot = sampleSnapshot(),
            recentLogs = hugeLogs,
            maxChars = 1024
        )
        assertTrue(report.length <= 1024)
        assertTrue(report.contains("[Diagnostic report truncated to size limit]"))

        assertEquals("Unknown", DiagnosticReportBuilder.formatRamTier(0L))
        assertEquals("8 GB tier", DiagnosticReportBuilder.formatRamTier(8L * gib))
        assertEquals("12 GB tier", DiagnosticReportBuilder.formatRamTier(12L * gib))
        assertEquals("16 GB tier", DiagnosticReportBuilder.formatRamTier(16L * gib))
        assertEquals("24 GB+ tier", DiagnosticReportBuilder.formatRamTier(24L * gib))

        assertEquals(
            "mobiinfer-diagnostics-202612171130.txt",
            DiagnosticReportBuilder.buildSafeDiagnosticFileName("2026-12-17 11:30")
        )
        assertEquals(
            "mobiinfer-diagnostics-report.txt",
            DiagnosticReportBuilder.buildSafeDiagnosticFileName("../bad/path")
        )
    }

    @Test
    fun redactsIpv6AndExtendedAndroidStoragePathsWhilePreservingLoopbackAndTimestamps() {
        val raw = """
            11:30:45.123 [runtime] Started server at [::1]:8080 and bind=::
            11:30:46.789 [net] Link-local fe80::1a2b:3c4d:5e6f:7890%wlan0
            11:30:47.001 [net] Bracketed http://[2001:db8::42]:8080/v1 and ula fd12:3456::1
            11:30:48.555 [net] Full 2001:0db8:85a3:0000:0000:8a2e:0370:7334 mapped ::ffff:192.0.2.42
            11:30:49.000 [fs] DE /data/user_de/0/com.mobiinfer.demo/files/secret.bin
            11:30:49.100 [fs] Self /storage/self/primary/Download/report.pdf and SD /storage/1234-ABCD/Notes/todo.md
        """.trimIndent()

        val clean = DiagnosticReportBuilder.sanitizeDiagnosticText(raw)

        // Timestamps and loopback/unspecified IPv6 must stay intact.
        assertTrue("Must preserve HH:MM:SS.SSS timestamp", clean.contains("11:30:45.123"))
        assertTrue("Must preserve HH:MM:SS.SSS timestamp", clean.contains("11:30:46.789"))
        assertTrue("Must preserve HH:MM:SS.SSS timestamp", clean.contains("11:30:49.100"))
        assertTrue("Must preserve ::1 loopback", clean.contains("[::1]:8080"))
        assertTrue("Must preserve :: unspecified", clean.contains("bind=::"))

        // Non-loopback IPv6 forms must be redacted cleanly.
        assertFalse(clean.contains("fe80::1a2b"))
        assertFalse(clean.contains("wlan0"))
        assertFalse(clean.contains("2001:db8::42"))
        assertFalse(clean.contains("fd12:3456::1"))
        assertFalse(clean.contains("8a2e:0370:7334"))
        assertFalse(clean.contains("192.0.2.42"))
        assertTrue("Bracketed IPv6 keeps brackets and port", clean.contains("http://[<redacted-ip>]:8080/v1"))

        // Android user_de, /storage/self/primary, and removable SD UUID paths must be redacted.
        assertFalse(clean.contains("/data/user_de/0"))
        assertFalse(clean.contains("/storage/self/primary"))
        assertFalse(clean.contains("/storage/1234-ABCD"))

        // Direct validator edge checks.
        assertFalse(DiagnosticReportBuilder.isNonLoopbackIpv6("11:30:45"))
        assertFalse(DiagnosticReportBuilder.isNonLoopbackIpv6("11:30:45.123"))
        assertFalse(DiagnosticReportBuilder.isNonLoopbackIpv6("::1"))
        assertFalse(DiagnosticReportBuilder.isNonLoopbackIpv6("::"))
        assertFalse(DiagnosticReportBuilder.isNonLoopbackIpv6("0:0:0:0:0:0:0:1"))
        assertTrue(DiagnosticReportBuilder.isNonLoopbackIpv6("2001:db8::42"))
        assertTrue(DiagnosticReportBuilder.isNonLoopbackIpv6("fe80::1%wlan0"))
        assertTrue(DiagnosticReportBuilder.isNonLoopbackIpv6("::ffff:192.0.2.42"))
    }

    @Test
    fun parsesCachedTier1ProfileHeaderAndShowsQuarantineWithoutMutatingCache() {
        val noBackupDir = File(tempDir.root, "no_backup")
        val capDir = File(noBackupDir, "capability").apply { mkdirs() }
        val tier1Json = """
            {
              "schema_version": 1,
              "source": "PROBED",
              "status": "READY",
              "cache_fingerprint": "abcdef0123456789",
              "sdk_int": 36,
              "abi": "arm64-v8a",
              "soc_model": "SM8850",
              "ram_bytes": 16000000000,
              "shipped_skels": [73, 75, 79, 81],
              "backends": {
                "HEXAGON": {
                  "status": "READY",
                  "reason_code": "",
                  "raw_arch": 81,
                  "selected_skel": 81
                },
                "VULKAN": {
                  "status": "FAILED",
                  "reason_code": "vk_mul_mat_q4k_failed",
                  "selected_skel": 0
                }
              }
            }
        """.trimIndent()
        val tier1File = File(capDir, "tier1.json").apply { writeText(tier1Json) }

        val cleanQuarantine = RuntimeBackendQuarantine(clockMs = { 10_000L })
        val header = DiagnosticReportBuilder.loadCapabilitySnapshotHeaderOrTier0(
            noBackupDir = noBackupDir,
            socModel = "FallbackSoc",
            sdkInt = 34,
            abi = "arm64-v8a",
            totalRamBytes = 8L * gib,
            cpuIsa = listOf("crc32", "asimddp", "fphp", "asimdhp", "i8mm", "bf16"),
            quarantine = cleanQuarantine,
        )
        assertEquals(1, header.schemaVersion)
        assertEquals("PROBED", header.source)
        assertEquals("READY", header.status)
        assertEquals(RamTier.RAM_16G, header.ramTier)
        assertEquals(VmemTier.HIGH, header.vmemTier)
        assertEquals("SM8850", header.socModel)
        assertEquals(36, header.sdkInt)
        assertEquals("arm64-v8a", header.abi)
        assertEquals(listOf(73, 75, 79, 81), header.shippedSkels)

        val formatted = DiagnosticReportBuilder.formatCapabilitySnapshotHeader(header)
        assertTrue(formatted.contains("## Device Capability Snapshot"))
        assertTrue(formatted.contains("schema_version: 1 | source: PROBED | status: READY"))
        assertTrue(formatted.contains("ram_tier: RAM_16G | vmem_tier: HIGH"))
        assertTrue(formatted.contains("soc_model: SM8850 | sdk_int: 36 | abi: arm64-v8a"))
        assertTrue(formatted.contains("cpu_isa: asimddp,asimdhp,bf16,crc32,fphp,i8mm"))
        assertTrue(formatted.contains("shipped_skels: v73,v75,v79,v81"))
        assertTrue(formatted.contains("backend.HEXAGON: status=READY reason_code=none selected_skel=v81"))
        assertTrue(formatted.contains("backend.VULKAN: status=FAILED reason_code=vk_mul_mat_q4k_failed selected_skel=none"))
        assertTrue(formatted.contains("runtime_quarantine: none"))

        // Quarantine active in session: header reflects quarantine & effective VMEM NONE,
        // while persisted tier1.json on disk remains completely untouched.
        cleanQuarantine.quarantine(
            RuntimeBackendQuarantine.Backend.HEXAGON,
            RuntimeBackendQuarantine.ReasonCodes.DSP_FATAL_TIMEOUT_0XC,
        )
        val quarantinedHeader = DiagnosticReportBuilder.loadCapabilitySnapshotHeaderOrTier0(
            noBackupDir = noBackupDir,
            socModel = "FallbackSoc",
            sdkInt = 34,
            abi = "arm64-v8a",
            totalRamBytes = 8L * gib,
            cpuIsa = listOf("crc32"),
            quarantine = cleanQuarantine,
        )
        assertEquals(VmemTier.NONE, quarantinedHeader.vmemTier)
        val quarantinedFormatted = DiagnosticReportBuilder.formatCapabilitySnapshotHeader(quarantinedHeader)
        assertTrue(quarantinedFormatted.contains("vmem_tier: NONE"))
        assertTrue(quarantinedFormatted.contains("runtime_quarantine: HEXAGON(dsp_fatal_timeout_0xc,hits=1,ttl=session)"))
        assertEquals(tier1Json, tier1File.readText())
    }

    @Test
    fun fallsBackToStaticTier0WhenCacheMissingOrCorruptedWithoutThrowing() {
        val noBackupDir = File(tempDir.root, "no_backup_corrupt")
        val capDir = File(noBackupDir, "capability").apply { mkdirs() }
        File(capDir, "tier1.json").writeText("{not-valid-json")

        val q = RuntimeBackendQuarantine(clockMs = { 1_000L })
        q.quarantine(
            RuntimeBackendQuarantine.Backend.VULKAN,
            RuntimeBackendQuarantine.ReasonCodes.VULKAN_DEVICE_LOST,
            durationMs = 30_000L,
        )

        val fallback = DiagnosticReportBuilder.loadCapabilitySnapshotHeaderOrTier0(
            noBackupDir = noBackupDir,
            socModel = "SM8750",
            sdkInt = 36,
            abi = "arm64-v8a",
            totalRamBytes = 16_000_000_000L,
            cpuIsa = listOf("crc32", "atomics", "asimddp"),
            shippedSkels = listOf(73, 75, 79, 81),
            quarantine = q,
        )
        assertEquals("STATIC_TIER0", fallback.source)
        assertEquals("UNKNOWN", fallback.status)
        assertEquals(RamTier.RAM_16G, fallback.ramTier)
        assertEquals(VmemTier.STANDARD, fallback.vmemTier)
        assertTrue(fallback.quarantineSummary.contains("VULKAN(vulkan_device_lost,hits=1,ttl=30s)"))

        // Missing noBackupDir also degrades cleanly to Tier 0.
        val missing = DiagnosticReportBuilder.loadCapabilitySnapshotHeaderOrTier0(
            noBackupDir = null,
            socModel = "SM8750",
            sdkInt = 36,
            abi = "arm64-v8a",
            totalRamBytes = 12_000_000_000L,
            quarantine = RuntimeBackendQuarantine(),
        )
        assertEquals("STATIC_TIER0", missing.source)
        assertEquals(RamTier.RAM_12G, missing.ramTier)
        assertNull(DiagnosticReportBuilder.parseCapabilityProfileJson("[]"))
        assertNull(DiagnosticReportBuilder.parseCapabilityProfileJson("{broken"))

        // DiagnosticReportBuilder.buildReport embeds the capability section automatically.
        val report = DiagnosticReportBuilder.buildReport(
            snapshot = sampleSnapshot().copy(capabilitySnapshot = fallback),
            recentLogs = "ok",
        )
        assertTrue(report.contains("## Device Capability Snapshot"))
        assertTrue(report.contains("source: STATIC_TIER0"))
        assertTrue(report.contains("VULKAN(vulkan_device_lost"))
    }

    @Test
    fun redactsPathsSerialNumbersSecretsAndHostileFieldsInCapabilityHeader() {
        val hostileJson = """
            {
              "schema_version": 1,
              "source": "PROBED /data/user/0/com.mobiinfer.demo/secret",
              "status": "FAILED",
              "sdk_int": 36,
              "abi": "arm64-v8a Bearer secret-tok-999",
              "soc_model": "SM8750 ro.serialno=SN9876543210",
              "ram_bytes": 12000000000,
              "cpu_isa": ["crc32", "/data/user/0/evil", "sk-secret12345678", "asimddp"],
              "shipped_skels": [79, -5, 9999],
              "backends": {
                "HEXAGON": {
                  "status": "FAILED",
                  "reason_code": "open /data/data/com.mobiinfer.demo/lib.so api_key=leak123 serial=DEV99999",
                  "selected_skel": 0
                }
              }
            }
        """.trimIndent()
        val parsed = DiagnosticReportBuilder.parseCapabilityProfileJson(
            rawJson = hostileJson,
            quarantine = RuntimeBackendQuarantine(),
        )
        assertNotNull(parsed)
        val rendered = DiagnosticReportBuilder.formatCapabilitySnapshotHeader(parsed!!)

        assertFalse(rendered.contains("/data/user/0"))
        assertFalse(rendered.contains("/data/data/"))
        assertFalse(rendered.contains("SN9876543210"))
        assertFalse(rendered.contains("DEV99999"))
        assertFalse(rendered.contains("secret-tok-999"))
        assertFalse(rendered.contains("sk-secret12345678"))
        assertFalse(rendered.contains("leak123"))
        assertTrue(rendered.contains("cpu_isa: asimddp,crc32"))
        assertTrue(rendered.contains("shipped_skels: v79"))

        // Direct sanitizeDiagnosticText redacts device identifiers (serial / android_id / imei).
        val idRaw = "ro.boot.serialno=ABC123456789 android_id=0123456789abcdef imei=358240051111110"
        val idClean = DiagnosticReportBuilder.sanitizeDiagnosticText(idRaw)
        assertFalse(idClean.contains("ABC123456789"))
        assertFalse(idClean.contains("0123456789abcdef"))
        assertFalse(idClean.contains("358240051111110"))
        assertTrue(idClean.contains("<redacted-id>"))
    }

    @Test
    fun crashReportCoordinatorEnrichesPendingCrashIdempotentlyAndNeverBlocks() {
        val noBackupDir = File(tempDir.root, "crash_no_backup")
        val capDir = File(noBackupDir, "capability").apply { mkdirs() }
        File(capDir, "tier1.json").writeText(
            """
            {
              "schema_version": 1,
              "source": "PROBED",
              "status": "READY",
              "sdk_int": 36,
              "abi": "arm64-v8a",
              "soc_model": "SM8750",
              "ram_bytes": 16000000000,
              "shipped_skels": [73, 75, 79, 81],
              "backends": {
                "HEXAGON": { "status": "READY", "reason_code": "", "raw_arch": 79, "selected_skel": 79 },
                "VULKAN": { "status": "READY", "reason_code": "", "selected_skel": 0 }
              }
            }
            """.trimIndent()
        )
        val q = RuntimeBackendQuarantine(clockMs = { 2_000L })
        q.quarantine(
            RuntimeBackendQuarantine.Backend.HEXAGON,
            RuntimeBackendQuarantine.ReasonCodes.DMABUF_OOM,
        )

        val baseReport = CrashReportStore.PendingCrashReport(
            clientReportId = "rpt001",
            crashType = CrashReportStore.TYPE_NATIVE_EXIT,
            exitTimestampMs = 1_700_000_000_000L,
            appVersion = "0.5.13",
            versionCode = 31L,
            androidRelease = "16",
            sdkInt = 36,
            deviceManufacturer = "TestOEM",
            deviceModel = "PhoneZ",
            socModel = "SM8750",
            abi = "arm64-v8a",
            summary = "CRASH_NATIVE (status=6)",
            reportText = """
                # MobiInfer Crash Report
                Crash Type: native_exit

                ## App & Device
                - App Version: 0.5.13 (code 31)
                - SoC / ABI: SM8750 / arm64-v8a

                ## Historical Process Exit
                - Reason: CRASH_NATIVE
            """.trimIndent(),
        )

        val enriched = CrashReportCoordinator.enrichPendingReport(
            report = baseReport,
            noBackupDir = noBackupDir,
            totalRamBytes = 16_000_000_000L,
            cpuIsa = listOf("crc32", "asimddp"),
            shippedSkels = listOf(79),
            quarantine = q,
        )
        assertTrue(enriched.reportText.contains("## Device Capability Snapshot"))
        assertTrue(enriched.reportText.contains("source: PROBED | status: READY"))
        assertTrue(enriched.reportText.contains("backend.HEXAGON: status=READY reason_code=none selected_skel=v79"))
        assertTrue(enriched.reportText.contains("runtime_quarantine: HEXAGON(dmabuf_oom,hits=1,ttl=session)"))
        assertTrue(
            "Capability snapshot should appear after App & Device and before Historical Process Exit",
            enriched.reportText.indexOf("## App & Device") <
                enriched.reportText.indexOf("## Device Capability Snapshot") &&
                enriched.reportText.indexOf("## Device Capability Snapshot") <
                enriched.reportText.indexOf("## Historical Process Exit"),
        )

        // Calling enrichment twice is strictly idempotent (no duplicate sections).
        val enrichedAgain = CrashReportCoordinator.enrichPendingReport(
            report = enriched,
            noBackupDir = noBackupDir,
            totalRamBytes = 16_000_000_000L,
            quarantine = q,
        )
        assertEquals(
            1,
            Regex("## Device Capability Snapshot").findAll(enrichedAgain.reportText).count(),
        )

        // Without cache directory, gracefully falls back to Tier 0 static summary without throwing.
        val fallbackCrash = CrashReportCoordinator.enrichPendingReport(
            report = baseReport,
            noBackupDir = null,
            totalRamBytes = 12_000_000_000L,
            cpuIsa = listOf("crc32"),
            shippedSkels = listOf(79),
            quarantine = RuntimeBackendQuarantine(),
        )
        assertTrue(fallbackCrash.reportText.contains("## Device Capability Snapshot"))
        assertTrue(fallbackCrash.reportText.contains("source: STATIC_TIER0"))
        assertTrue(fallbackCrash.reportText.contains("ram_tier: RAM_12G"))
        assertTrue(fallbackCrash.reportText.contains("## Historical Process Exit"))
    }
}
