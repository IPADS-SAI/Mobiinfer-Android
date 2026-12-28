package com.mobiinfer.demo

import java.io.File
import java.io.RandomAccessFile
import java.util.Locale

/**
 * Pure-Kotlin builder for privacy-safe diagnostic reports suitable for attaching
 * to GitHub bug reports.
 *
 * Security & privacy invariants:
 * - Never includes user chat messages, prompt text, or model responses.
 * - Redacts authorization headers / API keys (via [RuntimeLogBuffer.redactSensitive]),
 *   local filesystem paths (`/data/user/...`, `/data/data/...`, `/storage/emulated/...`,
 *   `/sdcard/...`, `/home/...`, Windows drive paths), `content://` and `file://` URIs,
 *   and non-loopback IPv4 addresses (preserving `127.0.0.1` and `0.0.0.0` bind-host info).
 * - Bounds total output cleanly ([MAX_REPORT_CHARS]) without splitting UTF-16 surrogate pairs.
 */
object DiagnosticReportBuilder {

    const val MAX_REPORT_CHARS: Int = 160_000
    const val CAPABILITY_SCHEMA_VERSION: Int = 1
    internal const val CAPABILITY_CACHE_DIR_NAME: String = "capability"
    internal const val CAPABILITY_TIER1_FILE_NAME: String = "tier1.json"
    internal const val CAPABILITY_TIER0_FILE_NAME: String = "tier0.json"
    private const val MAX_CAPABILITY_JSON_BYTES: Int = 64 * 1024
    internal const val CAPABILITY_SECTION_HEADER: String = "## Device Capability Snapshot"

    private val URI_SCHEME_REGEX = Regex(
        """(?i)\b(?:content|file)://[^\s"'<>)\]]+"""
    )
    private val DEVICE_IDENTIFIER_REGEX = Regex(
        """(?i)\b((?:ro\.(?:boot\.)?serialno|serial(?:_?no|_?number)?|android_id|imei|meid|device_?id)\s*[:=]\s*["']?)([^\s,"'&;}\r\n]+)"""
    )
    private val SAFE_UPPER_TOKEN_REGEX = Regex("[^A-Z0-9_-]+")
    private val SAFE_REASON_TOKEN_REGEX = Regex("[^A-Za-z0-9_.:-]+")
    private val SAFE_ISA_TOKEN_REGEX = Regex("^[a-z0-9_]{1,16}$")
    private val SAFE_SOC_CHARS_REGEX = Regex("[^A-Za-z0-9._ /()-]+")
    private val SAFE_ABI_CHARS_REGEX = Regex("[^A-Za-z0-9_-]+")
    private val SKEL_NUMBER_REGEX = Regex("^[vV]?(\\d{1,3})$")
    private val LOCAL_UNIX_PATH_REGEX = Regex(
        """(?<![A-Za-z0-9_])/(?:data/(?:user(?:_de)?/\d+|data|local/tmp)|storage/(?:emulated/\d+|self/primary|[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4})|sdcard|mnt/(?:user|sdcard|media_rw)|home|Users)/[^\s"'<>),;:\]]+"""
    )
    private val LOCAL_WINDOWS_PATH_REGEX = Regex(
        """(?<![A-Za-z0-9_])[A-Za-z]:\\[^\s"'<>),;:\]]+"""
    )
    private val IPV4_REGEX = Regex(
        """(?<![\d.])(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})(?![\d.])"""
    )
    private val BRACKETED_IPV6_REGEX = Regex(
        """\[([0-9A-Fa-f:.]+(?:%[A-Za-z0-9._-]+)?)]"""
    )
    private val UNBRACKETED_IPV6_REGEX = Regex(
        """(?<![A-Za-z0-9_:\[])([0-9A-Fa-f:.]{2,}(?:%[A-Za-z0-9._-]+)?)(?![A-Za-z0-9_:\]])"""
    )

    data class CapabilityBackendSummary(
        val backend: String,
        val status: String = "UNKNOWN",
        val reasonCode: String = "",
        val selectedSkel: Int = 0,
        val rawArch: Int = 0,
    )

    /**
     * Compact, strictly sanitized device capability summary suitable for
     * diagnostic exports and crash reports. Never carries local file paths,
     * device serial numbers, user prompts, or secrets.
     */
    data class CapabilitySnapshotHeader(
        val schemaVersion: Int = CAPABILITY_SCHEMA_VERSION,
        val source: String = "STATIC_TIER0",
        val status: String = "UNKNOWN",
        val ramTier: RamTier = RamTier.UNKNOWN,
        val vmemTier: VmemTier = VmemTier.NONE,
        val socModel: String = "Unknown",
        val sdkInt: Int = 0,
        val abi: String = "Unknown",
        val cpuIsa: List<String> = emptyList(),
        val shippedSkels: List<Int> = emptyList(),
        val backends: List<CapabilityBackendSummary> = emptyList(),
        val quarantineSummary: String = "none",
    )

    data class DiagnosticSnapshot(
        val appVersionName: String,
        val appVersionCode: Long,
        val androidRelease: String,
        val sdkInt: Int,
        val deviceManufacturer: String,
        val deviceModel: String,
        val socName: String? = null,
        val primaryAbi: String = "arm64-v8a",
        val totalRamBytes: Long = 0L,
        val availRamBytes: Long = 0L,
        val runtimeBackend: String,
        val activeModelId: String,
        val activeModelName: String,
        val modelLoaded: Boolean,
        val contextSizeTokens: Int,
        val maxContextSizeTokens: Int,
        val speculativeMode: String? = null,
        val elasticResizeEnabled: Boolean = true,
        val kvSnapshotEnabled: Boolean = true,
        val kvSnapshotEntryCount: Int = 0,
        val kvSnapshotTotalBytes: Long = 0L,
        val kvSnapshotMaxBytes: Long = ModelPrefsStore.DEFAULT_KV_SNAPSHOT_MAX_BYTES,
        val thermalStatus: String? = null,
        val localApiRunning: Boolean = false,
        val localApiLanEnabled: Boolean = false,
        val generatedAt: String,
        val recentRequestDiagnostics: List<String> = emptyList(),
        val capabilitySnapshot: CapabilitySnapshotHeader? = null
    )

    /**
     * Strips sensitive tokens, local filesystem paths, `content://`/`file://` URIs,
     * and non-loopback IPv4 addresses from diagnostic text or log lines.
     */
    fun sanitizeDiagnosticText(raw: String): String {
        if (raw.isEmpty()) return raw
        var out = RuntimeLogBuffer.redactSensitive(raw)
        out = DEVICE_IDENTIFIER_REGEX.replace(out) { "${it.groupValues[1]}<redacted-id>" }
        out = URI_SCHEME_REGEX.replace(out, "<redacted-uri>")
        out = LOCAL_UNIX_PATH_REGEX.replace(out, "<redacted-path>")
        out = LOCAL_WINDOWS_PATH_REGEX.replace(out, "<redacted-path>")
        out = redactIpv6(out)
        out = IPV4_REGEX.replace(out) { match ->
            val o1 = match.groupValues[1].toIntOrNull()
            val o2 = match.groupValues[2].toIntOrNull()
            val o3 = match.groupValues[3].toIntOrNull()
            val o4 = match.groupValues[4].toIntOrNull()
            if (o1 == null || o2 == null || o3 == null || o4 == null ||
                o1 !in 0..255 || o2 !in 0..255 || o3 !in 0..255 || o4 !in 0..255
            ) {
                match.value
            } else if ((o1 == 127 && o2 == 0 && o3 == 0 && o4 == 1) ||
                (o1 == 0 && o2 == 0 && o3 == 0 && o4 == 0)
            ) {
                match.value
            } else {
                "<redacted-ip>"
            }
        }
        return out
    }

    /**
     * Derives a concise physical RAM tier label (e.g., `12 GB tier`, `16 GB tier`).
     */
    fun formatRamTier(totalRamBytes: Long): String {
        return when (RamTier.fromBytes(totalRamBytes)) {
            RamTier.UNKNOWN -> "Unknown"
            RamTier.RAM_LE_6G -> "<=6 GB tier"
            RamTier.RAM_8G -> "8 GB tier"
            RamTier.RAM_12G -> "12 GB tier"
            RamTier.RAM_16G -> "16 GB tier"
            RamTier.RAM_24G_PLUS -> "24 GB+ tier"
        }
    }

    /**
     * Generates a safe ASCII filename for temporary `FileProvider` `.txt` diagnostic exports.
     */
    fun buildSafeDiagnosticFileName(timestamp: String): String {
        val digits = timestamp.filter { it.isDigit() }.take(14)
        val suffix = digits.ifEmpty { "report" }
        return "mobiinfer-diagnostics-$suffix.txt"
    }

    /**
     * Parses a persisted capability profile JSON (`tier1.json` or `tier0.json`)
     * into a strictly sanitized [CapabilitySnapshotHeader]. Returns `null` on
     * malformed or non-object input so callers can fall back to Tier 0 without
     * throwing.
     */
    fun parseCapabilityProfileJson(
        rawJson: String,
        cpuIsaFallback: Collection<String> = emptyList(),
        quarantine: RuntimeBackendQuarantine = RuntimeBackendQuarantine.shared,
        hyperOsDmaBufCapped: Boolean = false,
    ): CapabilitySnapshotHeader? {
        if (rawJson.isBlank() || rawJson.length > MAX_CAPABILITY_JSON_BYTES) return null
        val root = try {
            LocalServerChatClient.MinimalJson.parse(rawJson) as? Map<*, *>
        } catch (_: Throwable) {
            null
        } ?: return null

        val schemaVersion = (root["schema_version"] as? Number)?.toInt()
            ?.takeIf { it > 0 }
            ?: CAPABILITY_SCHEMA_VERSION
        val source = sanitizeUpperToken(root["source"] as? String, fallback = "STATIC")
        val status = sanitizeUpperToken(root["status"] as? String, fallback = "UNKNOWN")
        val sdkInt = ((root["sdk_int"] as? Number)?.toInt() ?: 0).coerceAtLeast(0)
        val socModel = sanitizeSocModel(root["soc_model"] as? String)
        val abi = sanitizeAbiToken(root["abi"] as? String)

        val ramBytes = (root["ram_bytes"] as? Number)?.toLong() ?: 0L
        val explicitRamTier = (root["ram_tier"] as? String)?.trim()?.uppercase(Locale.US)?.let { raw ->
            RamTier.entries.firstOrNull { it.name == raw }
        }
        val ramTier = explicitRamTier ?: RamTier.fromBytes(ramBytes)

        val cpuIsa = parseSanitizedIsaList(root["cpu_isa"]).ifEmpty {
            sanitizeIsaTokens(cpuIsaFallback)
        }
        val shippedSkels = parseSanitizedSkels(root["shipped_skels"])

        val backends = mutableListOf<CapabilityBackendSummary>()
        var hexagonArch = 0
        var hexagonUnavailable = false
        val backendsObj = root["backends"] as? Map<*, *>
        if (backendsObj != null) {
            val sortedKeys = backendsObj.keys.mapNotNull { it as? String }.sorted()
            for (rawBackendKey in sortedKeys) {
                val backendName = sanitizeUpperToken(rawBackendKey, fallback = "")
                if (backendName.isEmpty()) continue
                val entry = backendsObj[rawBackendKey] as? Map<*, *> ?: continue
                val backendStatus = sanitizeUpperToken(entry["status"] as? String, fallback = "UNKNOWN")
                val reasonCode = sanitizeReasonToken(entry["reason_code"] as? String)
                val selectedSkel = ((entry["selected_skel"] as? Number)?.toInt() ?: 0).coerceAtLeast(0)
                val rawArch = ((entry["raw_arch"] as? Number)?.toInt() ?: 0).coerceAtLeast(0)
                if (backendName == "HEXAGON") {
                    hexagonArch = if (selectedSkel > 0) selectedSkel else rawArch
                    hexagonUnavailable = backendStatus in setOf("NOT_PRESENT", "UNSUPPORTED", "FAILED")
                }
                backends += CapabilityBackendSummary(
                    backend = backendName,
                    status = backendStatus,
                    reasonCode = reasonCode,
                    selectedSkel = selectedSkel,
                    rawArch = rawArch,
                )
            }
        }

        val jsonHyperOsCap = (root["hyperos_dmabuf_cap"] as? Boolean) ?: false
        val effectiveHyperOsCap = hyperOsDmaBufCapped || jsonHyperOsCap
        val hexQuarantined = quarantine.isQuarantined(RuntimeBackendQuarantine.Backend.HEXAGON)
        val explicitVmemRaw = root["vmem_tier"]
        val vmemTier = when {
            hexagonUnavailable || hexQuarantined -> VmemTier.NONE
            explicitVmemRaw is String && explicitVmemRaw.isNotBlank() -> VmemTier.fromWire(explicitVmemRaw)
            explicitVmemRaw is Number -> VmemTier.fromNativeCode(explicitVmemRaw.toInt())
            else -> {
                val inferredArch = if (hexagonArch > 0) {
                    hexagonArch
                } else {
                    HexagonArch.fromSocModel(socModel)?.version ?: 0
                }
                VmemTier.resolve(
                    hexagonArchVersion = inferredArch,
                    ramTier = ramTier,
                    hyperOsDmaBufCapped = effectiveHyperOsCap,
                    hexagonQuarantined = hexQuarantined,
                )
            }
        }

        return CapabilitySnapshotHeader(
            schemaVersion = schemaVersion,
            source = source,
            status = status,
            ramTier = ramTier,
            vmemTier = vmemTier,
            socModel = socModel,
            sdkInt = sdkInt,
            abi = abi,
            cpuIsa = cpuIsa,
            shippedSkels = shippedSkels,
            backends = backends,
            quarantineSummary = sanitizeQuarantineSummary(quarantine.formatSanitizedSummary()),
        )
    }

    /**
     * Synthesizes a Tier 0 static capability header when no cached Tier 1/Tier 0
     * profile file is available. Pure, side-effect-free, and never throws.
     */
    fun buildStaticTier0CapabilityHeader(
        socModel: String?,
        sdkInt: Int,
        abi: String?,
        totalRamBytes: Long = 0L,
        cpuIsa: Collection<String> = emptyList(),
        shippedSkels: Collection<Int> = emptyList(),
        runtimeBackendHint: String? = null,
        quarantine: RuntimeBackendQuarantine = RuntimeBackendQuarantine.shared,
        hyperOsDmaBufCapped: Boolean = false,
    ): CapabilitySnapshotHeader {
        val cleanSoc = sanitizeSocModel(socModel)
        val cleanAbi = sanitizeAbiToken(abi)
        val ramTier = RamTier.fromBytes(totalRamBytes)
        val hexQuarantined = quarantine.isQuarantined(RuntimeBackendQuarantine.Backend.HEXAGON)
        val vkQuarantined = quarantine.isQuarantined(RuntimeBackendQuarantine.Backend.VULKAN)
        val inferredArch = HexagonArch.resolve(
            backendDescription = runtimeBackendHint,
            socModel = cleanSoc,
        )?.version ?: 0
        val cleanSkels = shippedSkels.filter { it in 1..999 }.distinct().sorted()
        val vmemTier = VmemTier.resolve(
            hexagonArchVersion = inferredArch,
            ramTier = ramTier,
            hyperOsDmaBufCapped = hyperOsDmaBufCapped,
            hexagonQuarantined = hexQuarantined,
        )
        val hexStatus = if (hexQuarantined) "QUARANTINED" else "UNKNOWN"
        val hexReason = if (hexQuarantined) {
            quarantine.activeRecord(RuntimeBackendQuarantine.Backend.HEXAGON)?.reasonCode.orEmpty()
        } else {
            "tier0_unprobed"
        }
        val vkStatus = if (vkQuarantined) "QUARANTINED" else "UNKNOWN"
        val vkReason = if (vkQuarantined) {
            quarantine.activeRecord(RuntimeBackendQuarantine.Backend.VULKAN)?.reasonCode.orEmpty()
        } else {
            "tier0_unprobed"
        }
        val selectedSkel = if (inferredArch in cleanSkels) inferredArch else 0
        return CapabilitySnapshotHeader(
            schemaVersion = CAPABILITY_SCHEMA_VERSION,
            source = "STATIC_TIER0",
            status = "UNKNOWN",
            ramTier = ramTier,
            vmemTier = vmemTier,
            socModel = cleanSoc,
            sdkInt = sdkInt.coerceAtLeast(0),
            abi = cleanAbi,
            cpuIsa = sanitizeIsaTokens(cpuIsa),
            shippedSkels = cleanSkels,
            backends = listOf(
                CapabilityBackendSummary(
                    backend = "HEXAGON",
                    status = hexStatus,
                    reasonCode = sanitizeReasonToken(hexReason),
                    selectedSkel = selectedSkel,
                    rawArch = inferredArch,
                ),
                CapabilityBackendSummary(
                    backend = "VULKAN",
                    status = vkStatus,
                    reasonCode = sanitizeReasonToken(vkReason),
                    selectedSkel = 0,
                    rawArch = 0,
                ),
            ),
            quarantineSummary = sanitizeQuarantineSummary(quarantine.formatSanitizedSummary()),
        )
    }

    /**
     * Loads a cached capability profile from `no_backup/capability/tier1.json`
     * (falling back to `tier0.json`) in read-only mode, or gracefully degrades
     * to a Tier 0 static snapshot when absent, unreadable, or corrupted.
     *
     * Never writes to disk and never throws.
     */
    fun loadCapabilitySnapshotHeaderOrTier0(
        noBackupDir: File?,
        socModel: String?,
        sdkInt: Int,
        abi: String?,
        totalRamBytes: Long = 0L,
        cpuIsa: Collection<String> = emptyList(),
        shippedSkels: Collection<Int> = emptyList(),
        runtimeBackendHint: String? = null,
        quarantine: RuntimeBackendQuarantine = RuntimeBackendQuarantine.shared,
        hyperOsDmaBufCapped: Boolean = false,
    ): CapabilitySnapshotHeader {
        if (noBackupDir != null) {
            val capDir = File(noBackupDir, CAPABILITY_CACHE_DIR_NAME)
            for (name in listOf(CAPABILITY_TIER1_FILE_NAME, CAPABILITY_TIER0_FILE_NAME)) {
                val file = File(capDir, name)
                val raw = readBoundedUtf8OrNull(file, MAX_CAPABILITY_JSON_BYTES) ?: continue
                val parsed = parseCapabilityProfileJson(
                    rawJson = raw,
                    cpuIsaFallback = cpuIsa,
                    quarantine = quarantine,
                    hyperOsDmaBufCapped = hyperOsDmaBufCapped,
                )
                if (parsed != null) {
                    return parsed.copy(
                        shippedSkels = parsed.shippedSkels.ifEmpty {
                            shippedSkels.filter { it in 1..999 }.distinct().sorted()
                        },
                        cpuIsa = parsed.cpuIsa.ifEmpty { sanitizeIsaTokens(cpuIsa) },
                    )
                }
            }
        }
        return buildStaticTier0CapabilityHeader(
            socModel = socModel,
            sdkInt = sdkInt,
            abi = abi,
            totalRamBytes = totalRamBytes,
            cpuIsa = cpuIsa,
            shippedSkels = shippedSkels,
            runtimeBackendHint = runtimeBackendHint,
            quarantine = quarantine,
            hyperOsDmaBufCapped = hyperOsDmaBufCapped,
        )
    }

    /**
     * Renders a compact, strictly sanitized Markdown section for diagnostic and
     * crash reports. Every field is re-sanitized so hostile inputs cannot leak
     * paths, device serial numbers, prompts, or credentials.
     */
    fun formatCapabilitySnapshotHeader(header: CapabilitySnapshotHeader): String {
        val sb = StringBuilder(512)
        val schema = header.schemaVersion.coerceAtLeast(1)
        val source = sanitizeUpperToken(header.source, fallback = "STATIC_TIER0")
        val status = sanitizeUpperToken(header.status, fallback = "UNKNOWN")
        val soc = sanitizeSocModel(header.socModel)
        val sdk = header.sdkInt.coerceAtLeast(0)
        val abi = sanitizeAbiToken(header.abi)
        val isaList = sanitizeIsaTokens(header.cpuIsa)
        val skelList = header.shippedSkels.filter { it in 1..999 }.distinct().sorted()
        val quarantineText = sanitizeQuarantineSummary(header.quarantineSummary)

        sb.append(CAPABILITY_SECTION_HEADER).append('\n')
        sb.append("- schema_version: ").append(schema)
            .append(" | source: ").append(source)
            .append(" | status: ").append(status).append('\n')
        sb.append("- ram_tier: ").append(header.ramTier.name)
            .append(" | vmem_tier: ").append(header.vmemTier.name).append('\n')
        sb.append("- soc_model: ").append(soc)
            .append(" | sdk_int: ").append(sdk)
            .append(" | abi: ").append(abi).append('\n')
        sb.append("- cpu_isa: ")
            .append(if (isaList.isEmpty()) "unknown" else isaList.joinToString(","))
            .append('\n')
        sb.append("- shipped_skels: ")
            .append(if (skelList.isEmpty()) "none" else skelList.joinToString(",") { "v$it" })
            .append('\n')

        val sortedBackends = header.backends
            .mapNotNull { b ->
                val name = sanitizeUpperToken(b.backend, fallback = "")
                if (name.isEmpty()) null else b.copy(backend = name)
            }
            .sortedBy { it.backend }
        if (sortedBackends.isEmpty()) {
            sb.append("- backends: none\n")
        } else {
            for (b in sortedBackends) {
                val st = sanitizeUpperToken(b.status, fallback = "UNKNOWN")
                val reason = sanitizeReasonToken(b.reasonCode).ifEmpty { "none" }
                val skel = if (b.selectedSkel > 0) "v${b.selectedSkel}" else "none"
                sb.append("- backend.").append(b.backend)
                    .append(": status=").append(st)
                    .append(" reason_code=").append(reason)
                    .append(" selected_skel=").append(skel)
                    .append('\n')
            }
        }
        sb.append("- runtime_quarantine: ").append(quarantineText).append('\n')
        return sb.toString()
    }

    /**
     * Idempotently inserts a sanitized capability snapshot section into an
     * existing report (such as a crash report) right after `## App & Device`
     * without exceeding [maxChars].
     */
    fun attachCapabilitySnapshotHeader(
        reportText: String,
        header: CapabilitySnapshotHeader,
        maxChars: Int = MAX_REPORT_CHARS,
    ): String {
        val cleanExisting = sanitizeDiagnosticText(reportText)
        if (cleanExisting.contains(CAPABILITY_SECTION_HEADER)) {
            return boundTextSafely(cleanExisting, maxChars)
        }
        val section = formatCapabilitySnapshotHeader(header)
        val merged = insertCapabilitySection(cleanExisting, section)
        return boundTextSafely(merged, maxChars)
    }

    /**
     * Scans `nativeLibraryDir` for shipped Hexagon HTP skeleton shared objects
     * (`libggml-htp-v<N>.so`) and returns sorted integer versions. Never throws.
     */
    fun discoverShippedSkels(nativeLibraryDir: String?): List<Int> {
        if (nativeLibraryDir.isNullOrBlank()) return emptyList()
        return try {
            val dir = File(nativeLibraryDir)
            if (!dir.isDirectory) return emptyList()
            val regex = Regex("^libggml-htp-v(\\d{1,3})\\.so$")
            dir.listFiles()
                ?.mapNotNull { file -> regex.matchEntire(file.name)?.groupValues?.getOrNull(1)?.toIntOrNull() }
                ?.filter { it in 1..999 }
                ?.distinct()
                ?.sorted()
                ?: emptyList()
        } catch (_: Throwable) {
            emptyList()
        }
    }

    /**
     * Builds a sanitized, bounded plain-text diagnostic report ready for bug reports.
     */
    fun buildReport(
        snapshot: DiagnosticSnapshot,
        recentLogs: String,
        maxChars: Int = MAX_REPORT_CHARS
    ): String {
        val sb = StringBuilder(4096)
        sb.append("# MobiInfer Diagnostic Report\n")
        sb.append("Generated: ").append(sanitizeSingleLine(snapshot.generatedAt).ifEmpty { "Unknown" }).append('\n')
        sb.append("Note: User chat messages and prompts are never included in this report.\n\n")

        sb.append("## App & Device\n")
        sb.append("- App Version: ")
            .append(sanitizeSingleLine(snapshot.appVersionName).ifEmpty { "Unknown" })
            .append(" (code ")
            .append(snapshot.appVersionCode.coerceAtLeast(0L))
            .append(")\n")
        sb.append("- Android: ")
            .append(sanitizeSingleLine(snapshot.androidRelease).ifEmpty { "Unknown" })
            .append(" (API ")
            .append(snapshot.sdkInt.coerceAtLeast(0))
            .append(")\n")
        val device = listOf(snapshot.deviceManufacturer, snapshot.deviceModel)
            .map { sanitizeSingleLine(it) }
            .filter { it.isNotEmpty() }
            .joinToString(" ")
            .ifEmpty { "Unknown" }
        sb.append("- Device: ").append(device).append('\n')
        val soc = sanitizeSingleLine(snapshot.socName).ifEmpty { "Unknown" }
        val abi = sanitizeSingleLine(snapshot.primaryAbi).ifEmpty { "Unknown" }
        sb.append("- SoC / ABI: ").append(soc).append(" / ").append(abi).append('\n')
        val ramSummary = if (snapshot.totalRamBytes > 0L) {
            val availText = if (snapshot.availRamBytes >= 0L) {
                StoragePreflight.formatStorageSize(snapshot.availRamBytes)
            } else {
                "Unknown"
            }
            val totalText = StoragePreflight.formatStorageSize(snapshot.totalRamBytes)
            "${formatRamTier(snapshot.totalRamBytes)} ($availText available / $totalText total)"
        } else {
            "Unknown"
        }
        sb.append("- Memory: ").append(ramSummary).append("\n\n")

        val capabilityHeader = try {
            snapshot.capabilitySnapshot ?: buildStaticTier0CapabilityHeader(
                socModel = snapshot.socName,
                sdkInt = snapshot.sdkInt,
                abi = snapshot.primaryAbi,
                totalRamBytes = snapshot.totalRamBytes,
                runtimeBackendHint = snapshot.runtimeBackend,
                quarantine = RuntimeBackendQuarantine.shared,
            )
        } catch (_: Throwable) {
            null
        }
        if (capabilityHeader != null) {
            sb.append(formatCapabilitySnapshotHeader(capabilityHeader)).append('\n')
        }

        sb.append("## Runtime & Model\n")
        sb.append("- Backend: ").append(sanitizeSingleLine(snapshot.runtimeBackend).ifEmpty { "Unknown" }).append('\n')
        val modelName = sanitizeSingleLine(snapshot.activeModelName).ifEmpty { "Unknown" }
        val modelId = sanitizeSingleLine(snapshot.activeModelId).ifEmpty { "unknown" }
        val loadedLabel = if (snapshot.modelLoaded) "loaded" else "not loaded"
        sb.append("- Active Model: ").append(modelName)
            .append(" (`").append(modelId).append("`, ").append(loadedLabel).append(")\n")
        sb.append("- Context Size: ")
            .append(snapshot.contextSizeTokens.coerceAtLeast(0))
            .append(" / max ")
            .append(snapshot.maxContextSizeTokens.coerceAtLeast(0))
            .append(" tokens\n")
        sb.append("- Speculative Decoding: ")
            .append(sanitizeSingleLine(snapshot.speculativeMode).ifEmpty { "Off" })
            .append('\n')
        sb.append("- Elastic Expert Cache: ")
            .append(if (snapshot.elasticResizeEnabled) "Enabled" else "Disabled")
            .append('\n')
        val kvUsed = ModelPrefsStore.formatKvSnapshotBytes(snapshot.kvSnapshotTotalBytes)
        val kvMax = ModelPrefsStore.formatKvSnapshotBytes(snapshot.kvSnapshotMaxBytes)
        sb.append("- KV Snapshot Store: ")
            .append(if (snapshot.kvSnapshotEnabled) "Enabled" else "Disabled")
            .append(" (")
            .append(snapshot.kvSnapshotEntryCount.coerceAtLeast(0))
            .append(" sessions, ")
            .append(kvUsed)
            .append(" / ")
            .append(kvMax)
            .append(")\n")
        sb.append("- Thermal Status: ")
            .append(sanitizeSingleLine(snapshot.thermalStatus).ifEmpty { "Unavailable" })
            .append('\n')
        val apiMode = when {
            !snapshot.localApiRunning -> "Stopped"
            snapshot.localApiLanEnabled -> "Running (LAN opt-in)"
            else -> "Running (127.0.0.1 loopback)"
        }
        sb.append("- Local API: ").append(apiMode).append("\n\n")

        if (snapshot.recentRequestDiagnostics.isNotEmpty()) {
            sb.append("## Recent Request Diagnostics\n")
            for (line in snapshot.recentRequestDiagnostics) {
                val sanitized = sanitizeSingleLine(line)
                if (sanitized.isNotEmpty()) {
                    sb.append(sanitized).append('\n')
                }
            }
            sb.append('\n')
        }

        sb.append("## Recent Runtime Logs (Sanitized)\n")
        val sanitizedLogs = sanitizeDiagnosticText(recentLogs).trim()
        if (sanitizedLogs.isEmpty()) {
            sb.append("(no runtime logs captured)\n")
        } else {
            sb.append(sanitizedLogs).append('\n')
        }

        val (bounded, _) = ConversationMarkdownExporter.truncateWithNotice(
            text = sb.toString(),
            maxChars = maxChars.coerceAtLeast(256),
            truncatedNotice = "... [Diagnostic report truncated to size limit]"
        )
        return bounded
    }

    private fun redactIpv6(input: String): String {
        if (!input.contains(':')) return input
        var out = BRACKETED_IPV6_REGEX.replace(input) { match ->
            val inner = match.groupValues[1]
            if (isNonLoopbackIpv6(inner)) "[<redacted-ip>]" else match.value
        }
        out = UNBRACKETED_IPV6_REGEX.replace(out) { match ->
            val candidate = match.groupValues[1]
            if (isNonLoopbackIpv6(candidate)) "<redacted-ip>" else match.value
        }
        return out
    }

    /**
     * Strictly validates IPv6 addresses (full 8-hextet, `::`-compressed, optional
     * `%zone`, and IPv4-mapped `::ffff:a.b.c.d`) while rejecting timestamps like
     * `11:30:45` / `11:30:45.123` and preserving loopback (`::1`) / unspecified (`::`).
     */
    internal fun isNonLoopbackIpv6(raw: String): Boolean {
        val host = raw.substringBefore('%')
        if (host.count { it == ':' } < 2) return false
        if (host.contains(":::")) return false

        val doubleColonIdx = host.indexOf("::")
        if (doubleColonIdx >= 0 && host.indexOf("::", doubleColonIdx + 2) >= 0) {
            return false // At most one "::" allowed in IPv6.
        }

        val hasCompressed = doubleColonIdx >= 0
        val leftPart = if (hasCompressed) host.substring(0, doubleColonIdx) else host
        val rightPart = if (hasCompressed) host.substring(doubleColonIdx + 2) else ""

        val leftTokens = if (leftPart.isEmpty()) emptyList() else leftPart.split(':')
        val rightTokens = if (rightPart.isEmpty()) emptyList() else rightPart.split(':')
        val allTokens = leftTokens + rightTokens

        val hextets = mutableListOf<Int>()
        for (idx in allTokens.indices) {
            val tok = allTokens[idx]
            if (tok.isEmpty()) return false
            if (tok.contains('.')) {
                // IPv4-mapped suffix is valid only as the final token.
                if (idx != allTokens.lastIndex) return false
                val octets = tok.split('.')
                if (octets.size != 4) return false
                val parsed = octets.map { it.toIntOrNull() ?: return false }
                if (parsed.any { it !in 0..255 }) return false
                hextets += ((parsed[0] shl 8) or parsed[1])
                hextets += ((parsed[2] shl 8) or parsed[3])
            } else {
                if (tok.length !in 1..4) return false
                val value = tok.toIntOrNull(16) ?: return false
                hextets += value
            }
        }

        val validGroupCount = if (hasCompressed) hextets.size <= 7 else hextets.size == 8
        if (!validGroupCount) return false

        // Expand into 8 hextets to check loopback (::1) and unspecified (::).
        val expanded = IntArray(8)
        if (!hasCompressed) {
            for (i in 0 until 8) expanded[i] = hextets[i]
        } else {
            val leftCount = leftTokens.size
            val rightCount = hextets.size - leftCount
            for (i in 0 until leftCount) expanded[i] = hextets[i]
            val rightStart = 8 - rightCount
            for (i in 0 until rightCount) expanded[rightStart + i] = hextets[leftCount + i]
        }

        val isUnspecified = expanded.all { it == 0 }
        val isLoopback = (0 until 7).all { expanded[it] == 0 } && expanded[7] == 1
        return !isUnspecified && !isLoopback
    }

    private fun sanitizeSingleLine(raw: String?): String {
        if (raw.isNullOrBlank()) return ""
        return sanitizeDiagnosticText(raw)
            .replace('\r', ' ')
            .replace('\n', ' ')
            .replace('\t', ' ')
            .filter { it.code >= 0x20 && it.code != 0x7F }
            .replace(Regex(" {2,}"), " ")
            .trim()
    }

    private fun sanitizeUpperToken(raw: String?, fallback: String): String {
        if (raw.isNullOrBlank()) return fallback
        val sanitized = sanitizeDiagnosticText(raw).trim().uppercase(Locale.US)
        val cleaned = SAFE_UPPER_TOKEN_REGEX.replace(sanitized, "_").trim('_').take(32)
        return cleaned.ifEmpty { fallback }
    }

    private fun sanitizeReasonToken(raw: String?): String {
        if (raw.isNullOrBlank()) return ""
        val redacted = sanitizeDiagnosticText(raw)
            .replace("<redacted-path>", "redacted")
            .replace("<redacted-uri>", "redacted")
            .replace("<redacted-ip>", "redacted")
            .replace("<redacted-id>", "redacted")
            .replace("[REDACTED]", "redacted")
        return SAFE_REASON_TOKEN_REGEX.replace(redacted.trim(), "_")
            .trim('_')
            .take(64)
    }

    private fun sanitizeSocModel(raw: String?): String {
        if (raw.isNullOrBlank()) return "Unknown"
        val redacted = sanitizeSingleLine(raw)
        if (redacted.contains("<redacted-") || redacted.contains("[REDACTED]")) {
            return "Unknown"
        }
        val cleaned = SAFE_SOC_CHARS_REGEX.replace(redacted, "").trim().take(48)
        return cleaned.ifEmpty { "Unknown" }
    }

    private fun sanitizeAbiToken(raw: String?): String {
        if (raw.isNullOrBlank()) return "Unknown"
        val redacted = sanitizeSingleLine(raw)
        if (redacted.contains("<redacted-") || redacted.contains("[REDACTED]")) {
            return "Unknown"
        }
        val cleaned = SAFE_ABI_CHARS_REGEX.replace(redacted, "").trim().take(32)
        return cleaned.ifEmpty { "Unknown" }
    }

    private fun sanitizeIsaTokens(rawTokens: Collection<String>): List<String> =
        rawTokens.asSequence()
            .map { it.trim().lowercase(Locale.US) }
            .filter { SAFE_ISA_TOKEN_REGEX.matches(it) }
            .distinct()
            .sorted()
            .take(16)
            .toList()

    private fun parseSanitizedIsaList(raw: Any?): List<String> {
        val items = raw as? List<*> ?: return emptyList()
        return sanitizeIsaTokens(items.mapNotNull { it as? String })
    }

    private fun parseSanitizedSkels(raw: Any?): List<Int> {
        val items = raw as? List<*> ?: return emptyList()
        return items.asSequence()
            .mapNotNull { item ->
                when (item) {
                    is Number -> item.toInt()
                    is String -> SKEL_NUMBER_REGEX.matchEntire(item.trim())
                        ?.groupValues?.getOrNull(1)?.toIntOrNull()
                    else -> null
                }
            }
            .filter { it in 1..999 }
            .distinct()
            .sorted()
            .toList()
    }

    private fun sanitizeQuarantineSummary(raw: String?): String {
        val cleaned = sanitizeSingleLine(raw).take(256)
        return cleaned.ifEmpty { "none" }
    }

    private fun readBoundedUtf8OrNull(file: File, maxBytes: Int): String? {
        return try {
            if (!file.isFile) return null
            val len = file.length()
            if (len <= 0L || len > maxBytes.toLong()) return null
            RandomAccessFile(file, "r").use { raf ->
                val buf = ByteArray(len.toInt())
                raf.readFully(buf)
                String(buf, Charsets.UTF_8)
            }
        } catch (_: Throwable) {
            null
        }
    }

    private fun insertCapabilitySection(reportText: String, capabilitySection: String): String {
        val appDeviceIdx = reportText.indexOf("## App & Device")
        if (appDeviceIdx < 0) {
            return capabilitySection + "\n" + reportText
        }
        val nextHeaderIdx = reportText.indexOf("\n## ", startIndex = appDeviceIdx + 1)
        return if (nextHeaderIdx >= 0) {
            val prefix = reportText.substring(0, nextHeaderIdx).trimEnd('\n')
            val suffix = reportText.substring(nextHeaderIdx + 1)
            "$prefix\n\n$capabilitySection\n$suffix"
        } else {
            reportText.trimEnd('\n') + "\n\n" + capabilitySection
        }
    }

    private fun boundTextSafely(text: String, maxChars: Int): String {
        val (bounded, _) = ConversationMarkdownExporter.truncateWithNotice(
            text = text,
            maxChars = maxChars.coerceAtLeast(256),
            truncatedNotice = "... [Diagnostic report truncated to size limit]"
        )
        return bounded
    }
}
