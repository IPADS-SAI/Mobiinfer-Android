package com.mobiinfer.demo

import android.app.ActivityManager
import android.app.ApplicationExitInfo
import android.content.Context
import android.content.SharedPreferences
import android.content.pm.PackageManager
import android.os.Build
import android.util.Log
import java.io.File
import java.io.PrintWriter
import java.io.StringWriter
import java.security.MessageDigest
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.UUID

/**
 * Persistent crash-capture and restart-detection store.
 *
 * Detects abnormal exits from the previous process run without ever uploading
 * anything automatically:
 * 1. Java/Kotlin uncaught exceptions captured synchronously via
 *    [installUncaughtExceptionHandler] before chaining to the default handler.
 * 2. Interrupted Hexagon HTP startup probe markers (`htp-probe.pending`).
 * 3. Native crashes / signals / ANRs reported by Android 11+ (API 30+)
 *    [ActivityManager.getHistoricalProcessExitReasons].
 *
 * All persisted text is sanitized via [DiagnosticReportBuilder.sanitizeDiagnosticText]
 * so user chat messages, local paths, API keys, and non-loopback IPs are never recorded.
 */
object CrashReportStore {

    private const val TAG = "CrashReportStore"
    internal const val PREFS_NAME = "crash_report_prefs"
    internal const val KEY_LAST_HANDLED_EXIT_TS = "last_handled_exit_ts"
    internal const val KEY_LAST_HANDLED_PROBE_TS = "last_handled_probe_ts"
    internal const val CRASH_DIR_NAME = "crash_reports"
    internal const val PENDING_FILE_NAME = "pending_crash.json"
    private const val HTP_PROBE_PENDING_NAME = "htp-probe.pending"
    private const val MAX_TRACE_BYTES = 64 * 1024
    internal const val MAX_REPORT_TEXT_CHARS = 150_000
    internal const val SIGNING_CERT_SHORT_HEX_LEN = 16
    internal const val MAX_SIGNING_CERT_DIGESTS = 4
    private val GIT_COMMIT_HEX_REGEX = Regex("^[0-9a-f]{7,40}$")
    private val SIGNING_CERT_FULL_HEX_REGEX = Regex("^[0-9a-f]{16,64}$")

    const val TYPE_UNCAUGHT_EXCEPTION = "uncaught_exception"
    const val TYPE_NATIVE_EXIT = "native_exit"
    const val TYPE_HTP_PROBE_CRASH = "htp_probe_crash"
    const val TYPE_ANR = "anr"
    const val TYPE_MANUAL = "manual"

    data class PendingCrashReport(
        val clientReportId: String,
        val crashType: String,
        val exitTimestampMs: Long,
        val appVersion: String,
        val versionCode: Long,
        val androidRelease: String,
        val sdkInt: Int,
        val deviceManufacturer: String,
        val deviceModel: String,
        val socModel: String,
        val abi: String,
        val summary: String,
        val reportText: String,
        val buildCommit: String = "unknown",
        val apkSigningCertSha256: String = "unknown",
    )

    data class HistoricalExitSample(
        val reason: Int,
        val status: Int,
        val timestampMs: Long,
        val importance: Int,
        val pssKb: Long,
        val rssKb: Long,
        val description: String?,
        val traceText: String?,
    )

    data class DeviceMetadata(
        val appVersion: String,
        val versionCode: Long,
        val androidRelease: String,
        val sdkInt: Int,
        val deviceManufacturer: String,
        val deviceModel: String,
        val socModel: String,
        val abi: String,
        val firmware: String,
        val kernel: String,
        val buildCommit: String = "unknown",
        val apkSigningCertSha256: String = "unknown",
        val officialSigningCertSha256: String = "",
    )

    @Volatile
    private var handlerInstalled = false

    @Volatile
    private var startupHtpProbePendingSnapshot: Pair<Long, String>? = null

    /**
     * Snapshots whether an interrupted `htp-probe.pending` marker was ALREADY on
     * disk at process startup — before [LlamaEngine] can start a fresh healthy
     * HTP probe on the current launch. Must be called from `Application.onCreate()`.
     */
    fun captureStartupProbeMarker(context: Context) {
        val probeFile = File(context.applicationContext.noBackupFilesDir, HTP_PROBE_PENDING_NAME)
        startupHtpProbePendingSnapshot = if (probeFile.isFile) {
            val ts = probeFile.lastModified().coerceAtLeast(1L)
            val text = runCatching { probeFile.readText(Charsets.UTF_8).take(16_384) }.getOrDefault("")
            ts to text
        } else {
            null
        }
    }

    fun installUncaughtExceptionHandler(context: Context) {
        if (handlerInstalled) return
        synchronized(this) {
            if (handlerInstalled) return
            val appCtx = context.applicationContext
            val previous = Thread.getDefaultUncaughtExceptionHandler()
            Thread.setDefaultUncaughtExceptionHandler { thread, throwable ->
                try {
                    val dir = crashDir(appCtx)
                    val meta = collectDeviceMetadata(appCtx)
                    val criticalTail = runCatching { CriticalLog.text(appCtx) }.getOrDefault("")
                    recordUncaughtException(
                        crashDir = dir,
                        meta = meta,
                        threadName = thread.name,
                        throwable = throwable,
                        criticalLogTail = criticalTail,
                        nowMs = System.currentTimeMillis(),
                    )
                } catch (e: Throwable) {
                    Log.w(TAG, "Failed to persist crash report", e)
                } finally {
                    previous?.uncaughtException(thread, throwable)
                }
            }
            handlerInstalled = true
        }
    }

    /**
     * Checks whether the previous process run ended abnormally and has not yet
     * been dismissed or uploaded by the user. Must be called off the main thread.
     */
    fun detectPendingCrashOnLaunch(context: Context): PendingCrashReport? {
        val appCtx = context.applicationContext
        val prefs = appCtx.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
        val dir = crashDir(appCtx)
        val meta = collectDeviceMetadata(appCtx)
        val probeSnapshot = startupHtpProbePendingSnapshot
        val criticalTail = runCatching { CriticalLog.text(appCtx) }.getOrDefault("")
        val runtimeLogs = runCatching {
            RuntimeLogBuffer.collectSnapshot(includeLogcat = false, header = "")
        }.getOrDefault("")
        val latestExit = collectLatestHistoricalExit(appCtx, prefs.getLong(KEY_LAST_HANDLED_EXIT_TS, 0L))

        return detectPendingCrash(
            crashDir = dir,
            prefs = prefs,
            meta = meta,
            htpProbePendingSnapshot = probeSnapshot,
            latestExit = latestExit,
            criticalLogTail = criticalTail,
            runtimeLogs = runtimeLogs,
        )
    }

    fun markDismissed(context: Context, report: PendingCrashReport) {
        val appCtx = context.applicationContext
        markHandled(
            crashDir = crashDir(appCtx),
            prefs = appCtx.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE),
            report = report,
        )
    }

    fun markUploaded(context: Context, report: PendingCrashReport) {
        val appCtx = context.applicationContext
        markHandled(
            crashDir = crashDir(appCtx),
            prefs = appCtx.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE),
            report = report,
        )
    }

    internal fun crashDir(context: Context): File =
        File(context.noBackupFilesDir, CRASH_DIR_NAME)

    internal fun recordUncaughtException(
        crashDir: File,
        meta: DeviceMetadata,
        threadName: String,
        throwable: Throwable,
        criticalLogTail: String = "",
        nowMs: Long = System.currentTimeMillis(),
    ): PendingCrashReport {
        val sw = StringWriter()
        throwable.printStackTrace(PrintWriter(sw))
        val excName = throwable.javaClass.name
        val excMsg = throwable.message?.replace('\n', ' ')?.trim().orEmpty()
        val rawSummary = if (excMsg.isNotEmpty()) "$excName: $excMsg" else excName
        val summary = DiagnosticReportBuilder.sanitizeDiagnosticText(rawSummary).take(220)

        val sb = StringBuilder(4096)
        appendHeader(sb, TYPE_UNCAUGHT_EXCEPTION, nowMs, meta)
        sb.append("## Uncaught Exception\n")
        sb.append("- Thread: ").append(threadName).append('\n')
        sb.append("- Summary: ").append(summary).append("\n\n")
        sb.append("```text\n")
        sb.append(sw.toString().trim()).append("\n```\n")
        if (criticalLogTail.isNotBlank()) {
            sb.append("\n## Critical Pipeline Trail\n")
            sb.append(RuntimeLogBuffer.redactParserTail(criticalLogTail).takeLast(24_000)).append('\n')
        }

        val report = PendingCrashReport(
            clientReportId = newClientReportId(),
            crashType = TYPE_UNCAUGHT_EXCEPTION,
            exitTimestampMs = nowMs,
            appVersion = meta.appVersion,
            versionCode = meta.versionCode,
            androidRelease = meta.androidRelease,
            sdkInt = meta.sdkInt,
            deviceManufacturer = meta.deviceManufacturer,
            deviceModel = meta.deviceModel,
            socModel = meta.socModel,
            abi = meta.abi,
            summary = summary,
            reportText = sanitizeAndBound(sb.toString()),
            buildCommit = sanitizeGitCommit(meta.buildCommit),
            apkSigningCertSha256 = sanitizeSigningCertSha256Short(meta.apkSigningCertSha256),
        )
        writePendingAtomic(crashDir, report)
        return report
    }

    internal fun detectPendingCrash(
        crashDir: File,
        prefs: SharedPreferences,
        meta: DeviceMetadata,
        htpProbePendingFile: File? = null,
        htpProbePendingSnapshot: Pair<Long, String>? = null,
        latestExit: HistoricalExitSample? = null,
        criticalLogTail: String = "",
        runtimeLogs: String = "",
    ): PendingCrashReport? {
        // 1. Existing persisted pending report (e.g. uncaught exception or unsubmitted retry).
        readPending(crashDir)?.let { return it }

        val lastExitTs = prefs.getLong(KEY_LAST_HANDLED_EXIT_TS, 0L)
        val lastProbeTs = prefs.getLong(KEY_LAST_HANDLED_PROBE_TS, 0L)

        // 2. Interrupted HTP startup probe marker (snapshotted in Application.onCreate()
        //    before LlamaEngine can create a fresh in-flight probe on this launch).
        val resolvedProbe: Pair<Long, String>? = htpProbePendingSnapshot ?: run {
            if (htpProbePendingFile != null && htpProbePendingFile.isFile) {
                val ts = htpProbePendingFile.lastModified().coerceAtLeast(1L)
                val trace = runCatching {
                    htpProbePendingFile.readText(Charsets.UTF_8).take(16_384)
                }.getOrDefault("")
                ts to trace
            } else {
                null
            }
        }
        if (resolvedProbe != null) {
            val (probeTs, probeTrace) = resolvedProbe
            if (probeTs > lastProbeTs) {
                val summary = buildString {
                    append("Hexagon HTP startup probe interrupted")
                    if (latestExit != null && isAbnormalExit(latestExit)) {
                        append(" (")
                        append(exitReasonName(latestExit.reason))
                        append(" status=").append(latestExit.status).append(')')
                    }
                }
                val sb = StringBuilder(4096)
                appendHeader(sb, TYPE_HTP_PROBE_CRASH, probeTs, meta)
                sb.append("## HTP Startup Probe Interrupted\n")
                sb.append("```text\n").append(probeTrace.ifBlank { "(empty marker)" }).append("\n```\n")
                if (latestExit != null) {
                    appendExitSection(sb, latestExit)
                }
                appendSupplementalLogs(sb, criticalLogTail, runtimeLogs)
                val report = PendingCrashReport(
                    clientReportId = newClientReportId(),
                    crashType = TYPE_HTP_PROBE_CRASH,
                    exitTimestampMs = maxOf(probeTs, latestExit?.timestampMs ?: 0L),
                    appVersion = meta.appVersion,
                    versionCode = meta.versionCode,
                    androidRelease = meta.androidRelease,
                    sdkInt = meta.sdkInt,
                    deviceManufacturer = meta.deviceManufacturer,
                    deviceModel = meta.deviceModel,
                    socModel = meta.socModel,
                    abi = meta.abi,
                    summary = DiagnosticReportBuilder.sanitizeDiagnosticText(summary).take(220),
                    reportText = sanitizeAndBound(sb.toString()),
                    buildCommit = sanitizeGitCommit(meta.buildCommit),
                    apkSigningCertSha256 = sanitizeSigningCertSha256Short(meta.apkSigningCertSha256),
                )
                writePendingAtomic(crashDir, report)
                return report
            }
        }

        // 3. Android 11+ historical abnormal process exit (native crash / ANR / foreground signal).
        if (latestExit != null &&
            isAbnormalExit(latestExit) &&
            latestExit.timestampMs > lastExitTs
        ) {
            val crashType = if (latestExit.reason == ApplicationExitInfo.REASON_ANR) {
                TYPE_ANR
            } else {
                TYPE_NATIVE_EXIT
            }
            val reasonLabel = exitReasonName(latestExit.reason)
            val desc = latestExit.description?.replace('\n', ' ')?.trim().orEmpty()
            val rawSummary = buildString {
                append(reasonLabel)
                append(" (status=").append(latestExit.status).append(')')
                if (latestExit.reason == ApplicationExitInfo.REASON_CRASH_NATIVE) {
                    append(": ").append(latestExit.traceText?.substringBefore('\n')
                        ?: desc.ifEmpty { "native trace unavailable" })
                } else if (desc.isNotEmpty()) append(": ").append(desc)
            }
            val sb = StringBuilder(4096)
            appendHeader(sb, crashType, latestExit.timestampMs, meta)
            appendExitSection(sb, latestExit)
            appendSupplementalLogs(sb, criticalLogTail, runtimeLogs)

            val report = PendingCrashReport(
                clientReportId = newClientReportId(),
                crashType = crashType,
                exitTimestampMs = latestExit.timestampMs,
                appVersion = meta.appVersion,
                versionCode = meta.versionCode,
                androidRelease = meta.androidRelease,
                sdkInt = meta.sdkInt,
                deviceManufacturer = meta.deviceManufacturer,
                deviceModel = meta.deviceModel,
                socModel = meta.socModel,
                abi = meta.abi,
                summary = DiagnosticReportBuilder.sanitizeDiagnosticText(rawSummary).take(220),
                reportText = sanitizeAndBound(sb.toString()),
                buildCommit = sanitizeGitCommit(meta.buildCommit),
                apkSigningCertSha256 = sanitizeSigningCertSha256Short(meta.apkSigningCertSha256),
            )
            writePendingAtomic(crashDir, report)
            return report
        }

        return null
    }

    internal fun markHandled(
        crashDir: File,
        prefs: SharedPreferences,
        report: PendingCrashReport,
        nowMs: Long = System.currentTimeMillis(),
    ) {
        val pendingFile = File(crashDir, PENDING_FILE_NAME)
        if (pendingFile.exists()) {
            pendingFile.delete()
        }
        val prevExit = prefs.getLong(KEY_LAST_HANDLED_EXIT_TS, 0L)
        // Advance past both the recorded crash timestamp and current wall clock so an
        // OS-recorded ApplicationExitInfo timestamp written moments after an uncaught
        // Java exception cannot re-trigger a duplicate prompt on the next launch.
        val handledExitTs = maxOf(prevExit, report.exitTimestampMs, nowMs)
        val editor = prefs.edit().putLong(KEY_LAST_HANDLED_EXIT_TS, handledExitTs)
        if (report.crashType == TYPE_HTP_PROBE_CRASH) {
            val prevProbe = prefs.getLong(KEY_LAST_HANDLED_PROBE_TS, 0L)
            if (report.exitTimestampMs > prevProbe) {
                editor.putLong(KEY_LAST_HANDLED_PROBE_TS, report.exitTimestampMs)
            }
        }
        editor.apply()
    }

    internal fun isAbnormalExit(exit: HistoricalExitSample): Boolean = when (exit.reason) {
        ApplicationExitInfo.REASON_CRASH,
        ApplicationExitInfo.REASON_CRASH_NATIVE,
        ApplicationExitInfo.REASON_ANR -> true
        ApplicationExitInfo.REASON_SIGNALED -> {
            // Routine OEM cached/background process kills send SIGKILL (status=9) at
            // IMPORTANCE_CACHED/BACKGROUND. Only treat foreground/service signals or
            // non-SIGKILL fatal signals (e.g. SIGABRT=6, SIGSEGV=11, SIGBUS=7) as crashes.
            val foregroundOrService = exit.importance in 1..ActivityManager.RunningAppProcessInfo.IMPORTANCE_FOREGROUND_SERVICE
            val isSigkill = exit.status == 9
            foregroundOrService && !isSigkill
        }
        else -> false
    }

    internal fun exitReasonName(reason: Int): String = when (reason) {
        ApplicationExitInfo.REASON_CRASH -> "CRASH"
        ApplicationExitInfo.REASON_CRASH_NATIVE -> "CRASH_NATIVE"
        ApplicationExitInfo.REASON_ANR -> "ANR"
        ApplicationExitInfo.REASON_SIGNALED -> "SIGNALED"
        ApplicationExitInfo.REASON_LOW_MEMORY -> "LOW_MEMORY"
        ApplicationExitInfo.REASON_EXIT_SELF -> "EXIT_SELF"
        ApplicationExitInfo.REASON_USER_REQUESTED -> "USER_REQUESTED"
        else -> "REASON_$reason"
    }

    internal fun computeSigningCertSha256Short(certBytesList: List<ByteArray>): String {
        if (certBytesList.isEmpty()) return "unknown"
        val digest = try {
            MessageDigest.getInstance("SHA-256")
        } catch (_: Exception) {
            return "unknown"
        }
        val hexDigits = "0123456789abcdef"
        val digests = certBytesList
            .asSequence()
            .filter { it.isNotEmpty() }
            .map { bytes ->
                digest.reset()
                val hash = digest.digest(bytes)
                val out = CharArray(SIGNING_CERT_SHORT_HEX_LEN)
                for (i in 0 until SIGNING_CERT_SHORT_HEX_LEN / 2) {
                    val v = hash[i].toInt() and 0xFF
                    out[i * 2] = hexDigits[v ushr 4]
                    out[i * 2 + 1] = hexDigits[v and 0x0F]
                }
                String(out)
            }
            .distinct()
            .sorted()
            .take(MAX_SIGNING_CERT_DIGESTS)
            .toList()
        return if (digests.isEmpty()) "unknown" else digests.joinToString(",")
    }

    internal fun sanitizeGitCommit(raw: String?): String {
        val cleaned = raw?.trim()?.lowercase(Locale.US).orEmpty()
        return if (GIT_COMMIT_HEX_REGEX.matches(cleaned)) cleaned.take(12) else "unknown"
    }

    internal fun sanitizeSigningCertSha256Short(raw: String?): String {
        if (raw.isNullOrBlank()) return "unknown"
        val tokens = raw.split(',')
            .asSequence()
            .map { it.trim().lowercase(Locale.US).replace(":", "") }
            .filter { SIGNING_CERT_FULL_HEX_REGEX.matches(it) }
            .map { it.take(SIGNING_CERT_SHORT_HEX_LEN) }
            .distinct()
            .sorted()
            .take(MAX_SIGNING_CERT_DIGESTS)
            .toList()
        return if (tokens.isEmpty()) "unknown" else tokens.joinToString(",")
    }

    internal fun resolveBuildSignatureStatus(
        actualSha256Short: String,
        officialSha256Short: String = "",
    ): String {
        val actual = sanitizeSigningCertSha256Short(actualSha256Short)
        if (actual == "unknown") return "unknown"
        val pinned = sanitizeSigningCertSha256Short(officialSha256Short)
        if (pinned == "unknown") return "unpinned"
        return if (actual == pinned) "official" else "unofficial"
    }

    internal fun serializePending(report: PendingCrashReport): String {
        val sb = StringBuilder(report.reportText.length + 512)
        sb.append('{')
        sb.append("\"client_report_id\":").append(LocalApiSnippetBuilder.jsonString(report.clientReportId))
        sb.append(",\"crash_type\":").append(LocalApiSnippetBuilder.jsonString(report.crashType))
        sb.append(",\"exit_timestamp_ms\":").append(report.exitTimestampMs)
        sb.append(",\"app_version\":").append(LocalApiSnippetBuilder.jsonString(report.appVersion))
        sb.append(",\"version_code\":").append(report.versionCode)
        sb.append(",\"build_commit\":").append(LocalApiSnippetBuilder.jsonString(sanitizeGitCommit(report.buildCommit)))
        sb.append(",\"apk_signing_cert_sha256\":").append(
            LocalApiSnippetBuilder.jsonString(sanitizeSigningCertSha256Short(report.apkSigningCertSha256))
        )
        sb.append(",\"android_release\":").append(LocalApiSnippetBuilder.jsonString(report.androidRelease))
        sb.append(",\"sdk_int\":").append(report.sdkInt)
        sb.append(",\"device_manufacturer\":").append(LocalApiSnippetBuilder.jsonString(report.deviceManufacturer))
        sb.append(",\"device_model\":").append(LocalApiSnippetBuilder.jsonString(report.deviceModel))
        sb.append(",\"soc_model\":").append(LocalApiSnippetBuilder.jsonString(report.socModel))
        sb.append(",\"abi\":").append(LocalApiSnippetBuilder.jsonString(report.abi))
        sb.append(",\"summary\":").append(LocalApiSnippetBuilder.jsonString(report.summary))
        sb.append(",\"report_text\":").append(LocalApiSnippetBuilder.jsonString(report.reportText))
        sb.append('}')
        return sb.toString()
    }

    internal fun deserializePending(raw: String): PendingCrashReport? {
        val parsed = try {
            LocalServerChatClient.MinimalJson.parse(raw) as? Map<*, *>
        } catch (_: Exception) {
            null
        } ?: return null
        val id = (parsed["client_report_id"] as? String)?.takeIf { it.isNotBlank() } ?: return null
        val text = (parsed["report_text"] as? String)?.takeIf { it.isNotBlank() } ?: return null
        return PendingCrashReport(
            clientReportId = id,
            crashType = (parsed["crash_type"] as? String)?.ifBlank { TYPE_UNCAUGHT_EXCEPTION }
                ?: TYPE_UNCAUGHT_EXCEPTION,
            exitTimestampMs = (parsed["exit_timestamp_ms"] as? Number)?.toLong() ?: 0L,
            appVersion = (parsed["app_version"] as? String).orEmpty().ifBlank { "unknown" },
            versionCode = (parsed["version_code"] as? Number)?.toLong() ?: 0L,
            androidRelease = (parsed["android_release"] as? String).orEmpty().ifBlank { "unknown" },
            sdkInt = (parsed["sdk_int"] as? Number)?.toInt() ?: 0,
            deviceManufacturer = (parsed["device_manufacturer"] as? String).orEmpty(),
            deviceModel = (parsed["device_model"] as? String).orEmpty().ifBlank { "unknown" },
            socModel = (parsed["soc_model"] as? String).orEmpty().ifBlank { "unknown" },
            abi = (parsed["abi"] as? String).orEmpty().ifBlank { "arm64-v8a" },
            summary = DiagnosticReportBuilder.sanitizeDiagnosticText((parsed["summary"] as? String).orEmpty()),
            reportText = DiagnosticReportBuilder.sanitizeDiagnosticText(text),
            buildCommit = sanitizeGitCommit(parsed["build_commit"] as? String),
            apkSigningCertSha256 = sanitizeSigningCertSha256Short(parsed["apk_signing_cert_sha256"] as? String),
        )
    }

    internal fun writePendingAtomic(crashDir: File, report: PendingCrashReport) {
        crashDir.mkdirs()
        val tmp = File(crashDir, "$PENDING_FILE_NAME.tmp")
        val target = File(crashDir, PENDING_FILE_NAME)
        tmp.writeText(serializePending(report), Charsets.UTF_8)
        if (!tmp.renameTo(target)) {
            target.writeText(serializePending(report), Charsets.UTF_8)
            tmp.delete()
        }
    }

    internal fun readPending(crashDir: File): PendingCrashReport? {
        val file = File(crashDir, PENDING_FILE_NAME)
        if (!file.isFile) return null
        val raw = runCatching { file.readText(Charsets.UTF_8) }.getOrNull() ?: return null
        val parsed = deserializePending(raw)
        if (parsed == null) {
            file.delete()
        }
        return parsed
    }

    private fun collectApkSigningCertSha256Short(context: Context): String = runCatching {
        val pm = context.packageManager
        val pkgName = context.packageName
        val certBytes: List<ByteArray> = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            val info = pm.getPackageInfo(pkgName, PackageManager.GET_SIGNING_CERTIFICATES)
            val signingInfo = info.signingInfo
            val signers = signingInfo?.apkContentsSigners?.takeIf { it.isNotEmpty() }
                ?: signingInfo?.signingCertificateHistory?.takeIf { it.isNotEmpty() }?.let { arrayOf(it.last()) }
                ?: emptyArray()
            signers.map { it.toByteArray() }
        } else {
            @Suppress("DEPRECATION")
            val info = pm.getPackageInfo(pkgName, PackageManager.GET_SIGNATURES)
            @Suppress("DEPRECATION")
            info.signatures?.map { it.toByteArray() }.orEmpty()
        }
        computeSigningCertSha256Short(certBytes)
    }.getOrDefault("unknown")

    private fun collectDeviceMetadata(context: Context): DeviceMetadata {
        val soc = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            Build.SOC_MODEL.orEmpty().ifBlank { Build.HARDWARE.orEmpty() }
        } else {
            Build.HARDWARE.orEmpty()
        }
        val abi = Build.SUPPORTED_ABIS.firstOrNull().orEmpty().ifBlank { "arm64-v8a" }
        return DeviceMetadata(
            appVersion = UpdateChecker.installedVersionName(context),
            versionCode = UpdateChecker.installedVersionCode(context).toLong(),
            androidRelease = Build.VERSION.RELEASE.orEmpty().ifBlank { "unknown" },
            sdkInt = Build.VERSION.SDK_INT,
            deviceManufacturer = Build.MANUFACTURER.orEmpty(),
            deviceModel = Build.MODEL.orEmpty().ifBlank { "unknown" },
            socModel = soc.ifBlank { "unknown" },
            abi = abi,
            firmware = Build.DISPLAY.orEmpty(),
            kernel = System.getProperty("os.version").orEmpty(),
            buildCommit = sanitizeGitCommit(BuildConfig.GIT_COMMIT),
            apkSigningCertSha256 = collectApkSigningCertSha256Short(context),
            officialSigningCertSha256 = BuildConfig.OFFICIAL_SIGNING_CERT_SHA256_SHORT,
        )
    }

    private fun collectLatestHistoricalExit(context: Context, lastHandled: Long): HistoricalExitSample? {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.R) return null
        return runCatching {
            val am = context.getSystemService(ActivityManager::class.java) ?: return null
            val procName = context.applicationInfo.processName
            val info = am.getHistoricalProcessExitReasons(context.packageName, 0, 10)
                .firstOrNull { it.processName == procName }
                ?: return null
            if (info.timestamp <= lastHandled) return null
            val trace = runCatching {
                info.traceInputStream?.use { stream ->
                    if (info.reason == ApplicationExitInfo.REASON_CRASH_NATIVE) {
                        return@use NativeExitTrace.read(stream)
                    }
                    val buf = ByteArray(MAX_TRACE_BYTES)
                    var offset = 0
                    while (offset < buf.size) {
                        val n = stream.read(buf, offset, buf.size - offset)
                        if (n <= 0) break
                        offset += n
                    }
                    if (offset > 0) String(buf, 0, offset, Charsets.UTF_8) else null
                }
            }.getOrNull()
            HistoricalExitSample(
                reason = info.reason,
                status = info.status,
                timestampMs = info.timestamp,
                importance = info.importance,
                pssKb = info.pss,
                rssKb = info.rss,
                description = info.description,
                traceText = trace,
            )
        }.getOrNull()
    }

    private fun appendHeader(
        sb: StringBuilder,
        crashType: String,
        timestampMs: Long,
        meta: DeviceMetadata,
    ) {
        val ts = SimpleDateFormat("yyyy-MM-dd HH:mm:ss 'UTC'", Locale.US).apply {
            timeZone = java.util.TimeZone.getTimeZone("UTC")
        }.format(Date(timestampMs))
        sb.append("# MobiInfer Crash Report\n")
        sb.append("Crash Type: ").append(crashType).append('\n')
        sb.append("Timestamp: ").append(ts).append('\n')
        sb.append("Note: User chat messages and prompts are never included.\n\n")
        sb.append("## App & Device\n")
        sb.append("- App Version: ").append(meta.appVersion).append(" (code ").append(meta.versionCode).append(")\n")
        val commit = sanitizeGitCommit(meta.buildCommit)
        val sigDigest = sanitizeSigningCertSha256Short(meta.apkSigningCertSha256)
        val sigStatus = resolveBuildSignatureStatus(sigDigest, meta.officialSigningCertSha256)
        sb.append("- Build Commit: ").append(commit).append('\n')
        sb.append("- APK Signing Cert (SHA-256): ").append(sigDigest)
        if (sigStatus == "official" || sigStatus == "unofficial") {
            sb.append(" (").append(sigStatus).append(')')
        }
        sb.append('\n')
        sb.append("- Android: ").append(meta.androidRelease).append(" (API ").append(meta.sdkInt).append(")\n")
        sb.append("- Device: ").append(listOf(meta.deviceManufacturer, meta.deviceModel).filter { it.isNotBlank() }.joinToString(" ")).append('\n')
        sb.append("- SoC / ABI: ").append(meta.socModel).append(" / ").append(meta.abi).append('\n')
        if (meta.firmware.isNotBlank() || meta.kernel.isNotBlank()) {
            sb.append("- Firmware / Kernel: ").append(meta.firmware).append(" / ").append(meta.kernel).append('\n')
        }
        sb.append('\n')
    }

    private fun appendExitSection(sb: StringBuilder, exit: HistoricalExitSample) {
        sb.append("## Historical Process Exit\n")
        sb.append("- Reason: ").append(exitReasonName(exit.reason)).append(" (code=").append(exit.reason).append(")\n")
        sb.append("- Status: ").append(exit.status).append('\n')
        sb.append("- Importance: ").append(exit.importance)
            .append(", PSS=").append(exit.pssKb).append(" KB")
            .append(", RSS=").append(exit.rssKb).append(" KB\n")
        if (!exit.description.isNullOrBlank()) {
            sb.append("- Description: ").append(exit.description.trim()).append('\n')
        }
        if (!exit.traceText.isNullOrBlank()) {
            sb.append("\n### Exit Trace\n```text\n")
            sb.append(exit.traceText.take(48_000).trim()).append("\n```\n")
        }
        sb.append('\n')
    }

    private fun appendSupplementalLogs(
        sb: StringBuilder,
        criticalLogTail: String,
        runtimeLogs: String,
    ) {
        if (criticalLogTail.isNotBlank()) {
            sb.append("## Critical Pipeline Trail\n```text\n")
            sb.append(RuntimeLogBuffer.redactParserTail(criticalLogTail).takeLast(24_000).trim()).append("\n```\n\n")
        }
        if (runtimeLogs.isNotBlank()) {
            sb.append("## Recent Runtime Log\n```text\n")
            sb.append(RuntimeLogBuffer.redactParserTail(runtimeLogs).takeLast(32_000).trim()).append("\n```\n")
        }
    }

    private fun sanitizeAndBound(raw: String): String {
        val sanitized = DiagnosticReportBuilder.sanitizeDiagnosticText(raw)
        if (sanitized.length <= MAX_REPORT_TEXT_CHARS) return sanitized
        var cut = MAX_REPORT_TEXT_CHARS
        if (cut > 0 && Character.isHighSurrogate(sanitized[cut - 1])) {
            cut -= 1
        }
        return sanitized.substring(0, cut) + "\n...[truncated]"
    }

    private fun newClientReportId(): String =
        UUID.randomUUID().toString().replace("-", "")
}
