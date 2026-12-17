package com.mobiinfer.demo

import android.app.ActivityManager
import android.content.Context
import android.os.Build
import android.util.AtomicFile
import android.util.Log
import org.json.JSONArray
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.FileOutputStream
import java.io.InputStream
import java.nio.ByteBuffer
import java.nio.charset.CodingErrorAction
import java.security.MessageDigest
import java.util.Locale
import java.util.concurrent.ConcurrentHashMap

private data class TrustedFile(val path: String, val size: Long, val mtimeMs: Long)
private data class TrustRecord(val modelId: String, val manifestName: String, val revision: String, val files: List<TrustedFile>)

internal object MoeProfile {
    private const val TAG = "MoeProfile"
    const val TRUST_DIR = "moe-trust"
    const val PROFILE_DIR = "moe-profiles"
    private const val MAX_PROFILE_BYTES = 64 * 1024
    private const val MAX_TRUST_BYTES = 512 * 1024
    private const val MAX_EXPERT_MANIFEST_BYTES = 8 * 1024 * 1024
    private const val MAX_JSON_DEPTH = 16
    private val expertManifestCache = ConcurrentHashMap<String, Pair<String, List<String>>>()
    private val routedFamilies = setOf("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps", "ffn_gate_up_exps")
    private const val GIB = 1L shl 30
    private val HEX64 = Regex("^[0-9a-f]{64}$")

    fun ramTierGib(totalMemBytes: Long): Int =
        if (totalMemBytes <= 0L) 0 else (1L + (totalMemBytes - 1) / GIB).toInt()

    internal fun normalizeRelativePath(raw: String): String? {
        val p = raw.replace('\\', '/').removePrefix("./")
        if (p.isEmpty() || p.startsWith('/') || p.contains('\u0000')) return null
        val parts = p.split('/')
        return if (parts.any { it.isEmpty() || it == "." || it == ".." }) null else parts.joinToString("/")
    }

    private fun normalizedEntries(entries: List<Pair<String, String>>): Map<String, String>? {
        val out = sortedMapOf<String, String>()
        for ((shaRaw, pathRaw) in entries) {
            val sha = shaRaw.lowercase(Locale.ROOT)
            if (!HEX64.matches(sha)) return null
            val path = normalizeRelativePath(pathRaw) ?: return null
            val prev = out[path]
            if (prev != null && prev != sha) return null
            out[path] = sha
        }
        return out
    }

    private fun revisionOf(entries: Map<String, String>): String {
        val text = buildString { for ((path, sha) in entries) append(sha).append("  ").append(path).append('\n') }
        return MessageDigest.getInstance("SHA-256").digest(text.toByteArray(Charsets.UTF_8))
            .joinToString("") { "%02x".format(Locale.ROOT, it) }
    }

    internal fun revision(entries: List<Pair<String, String>>): String? =
        normalizedEntries(entries)?.takeIf { it.isNotEmpty() }?.let(::revisionOf)

    internal fun expertPaths(model: ModelInfo, entries: List<Pair<String, String>>): List<String>? {
        val dir = normalizeRelativePath(model.expertsDirectory ?: return null) ?: return null
        val paths = linkedSetOf("$dir/manifest.json")
        for ((family, raw) in entries) {
            if (family !in routedFamilies) continue
            // Native shard paths use POSIX separators on Android.
            if ('\\' in raw) return null
            val name = normalizeRelativePath(raw) ?: return null
            paths.add("$dir/$name")
        }
        return paths.toList().takeIf { it.size > 1 }
    }

    internal fun expertPaths(modelRoot: File, model: ModelInfo): List<String>? {
        return try {
            val root = modelRoot.canonicalFile
            val dir = normalizeRelativePath(model.expertsDirectory ?: return null) ?: return null
            val manifest = child(root, "$dir/manifest.json") ?: return null
            val key = File(root, "$dir/manifest.json").path
            val fingerprint = "${manifest.path}:${manifest.length()}:${manifest.lastModified()}"
            val cached = expertManifestCache[key]
            if (cached != null && cached.first == fingerprint) return cached.second
            val text = readText(manifest, MAX_EXPERT_MANIFEST_BYTES) ?: return null
            val items = JSONObject(text).opt("entries") as? JSONArray ?: return null
            val entries = ArrayList<Pair<String, String>>(items.length())
            for (i in 0 until items.length()) {
                val item = items.opt(i) as? JSONObject ?: return null
                val family = item.opt("tensor_family") as? String ?: return null
                if (family !in routedFamilies) continue
                val path = item.opt("repacked_file") as? String ?: return null
                entries.add(family to path)
            }
            val paths = expertPaths(model, entries) ?: return null
            expertManifestCache[key] = fingerprint to paths
            paths
        } catch (_: Exception) {
            null
        }
    }

    internal fun missingFile(modelRoot: File, paths: List<String>): File? {
        val root = modelRoot.canonicalFile
        for (path in paths) {
            val file = child(root, path) ?: return File(root, path)
            if (!file.isFile || !file.canRead() || file.length() == 0L) return file
        }
        return null
    }

    private fun requiredPaths(modelRoot: File, model: ModelInfo): List<String>? {
        val main = normalizeRelativePath(model.ggufFileName) ?: return null
        val experts = expertPaths(modelRoot, model) ?: return null
        val draft = if (!model.draftOptionalForInference && model.draftFileName != null) {
            listOf(normalizeRelativePath(model.draftFileName) ?: return null)
        } else {
            emptyList()
        }
        return listOf(main) + experts + draft
    }

    private fun child(root: File, relative: String): File? = try {
        File(root, relative).canonicalFile.takeIf { it.path.startsWith(root.path + File.separator) }
    } catch (_: Exception) {
        null
    }

    internal fun recordTrust(
        trustFile: File,
        modelRoot: File,
        model: ModelInfo,
        manifestName: String,
        manifestEntries: List<Pair<String, String>>,
        extraEntries: List<Pair<String, String>>,
    ): Boolean {
        return try {
            val required = requiredPaths(modelRoot, model) ?: return false
            if (model.id.isBlank() || manifestName.isBlank()) return false
            val entries = normalizedEntries(manifestEntries + extraEntries) ?: return false
            if (entries.isEmpty() || required.any { it !in entries }) return false
            val root = modelRoot.canonicalFile
            val files = JSONArray()
            for (path in entries.keys) {
                val file = child(root, path) ?: return false
                if (!file.isFile || !file.canRead() || file.length() <= 0L) return false
                files.put(JSONObject().put("path", path).put("size", file.length()).put("mtime_ms", file.lastModified()))
            }
            val json = JSONObject().put("v", 1).put("model_id", model.id).put("manifest_name", manifestName)
                .put("revision", revisionOf(entries)).put("files", files)
            trustFile.parentFile?.mkdirs()
            val atomic = AtomicFile(trustFile)
            var out: FileOutputStream? = null
            try {
                out = atomic.startWrite()
                out.write(json.toString().toByteArray(Charsets.UTF_8))
                atomic.finishWrite(out)
                true
            } catch (e: Exception) {
                if (out != null) {
                    try {
                        atomic.failWrite(out)
                    } catch (_: Exception) {
                        // Best-effort rollback of failed atomic write.
                    }
                }
                Log.w(TAG, "Failed to write trust record: ${e.message}")
                false
            }
        } catch (e: Exception) {
            Log.w(TAG, "Failed to record package identity: ${e.message}")
            false
        }
    }

    internal fun invalidateTrust(trustFile: File) {
        AtomicFile(trustFile).delete()
    }

    private fun parseTrust(o: JSONObject): TrustRecord? {
        if (o.length() != 5 || (o.opt("v") as? Int) != 1) return null
        val id = o.opt("model_id") as? String ?: return null
        val manifest = o.opt("manifest_name") as? String ?: return null
        val rev = o.opt("revision") as? String ?: return null
        if (id.isBlank() || manifest.isBlank() || !HEX64.matches(rev)) return null
        val arr = o.opt("files") as? JSONArray ?: return null
        val files = ArrayList<TrustedFile>(arr.length())
        val seen = HashSet<String>()
        for (i in 0 until arr.length()) {
            val item = arr.opt(i) as? JSONObject ?: return null
            val raw = item.opt("path") as? String ?: return null
            val path = normalizeRelativePath(raw) ?: return null
            val size = (item.opt("size") as? Number)?.toLong() ?: return null
            val mtime = (item.opt("mtime_ms") as? Number)?.toLong() ?: return null
            if (item.length() != 3 || path != raw || size <= 0L || mtime < 0L || !seen.add(path)) return null
            files.add(TrustedFile(path, size, mtime))
        }
        return if (files.isEmpty()) null else TrustRecord(id, manifest, rev, files)
    }

    private fun decodeText(bytes: ByteArray): String? = try {
        Charsets.UTF_8.newDecoder()
            .onMalformedInput(CodingErrorAction.REPORT)
            .onUnmappableCharacter(CodingErrorAction.REPORT)
            .decode(ByteBuffer.wrap(bytes))
            .toString()
    } catch (_: Exception) {
        null
    }

    internal fun readBoundedBytes(input: InputStream, max: Int): ByteArray? {
        if (max < 0) return null
        val out = ByteArrayOutputStream(minOf(max, 4096))
        val buf = ByteArray(4096)
        var total = 0
        while (true) {
            val n = input.read(buf)
            if (n < 0) break
            if (n == 0) continue
            if (n > max - total) return null
            out.write(buf, 0, n)
            total += n
        }
        return out.toByteArray()
    }

    internal fun readText(file: File, max: Int): String? {
        return try {
            if (!file.isFile || !file.canRead() || file.length() > max) return null
            file.inputStream().use { readBoundedBytes(it, max) }?.let(::decodeText)
        } catch (_: Exception) {
            null
        }
    }

    private fun readTrust(file: File): TrustRecord? = try {
        AtomicFile(file).openRead().use { readBoundedBytes(it, MAX_TRUST_BYTES) }
            ?.let(::decodeText)?.let { JSONObject(it) }?.let(::parseTrust)
    } catch (_: Exception) {
        null
    }

    internal fun escapeJsonString(value: String): String {
        val sb = StringBuilder(value.length + 2)
        sb.append('"')
        for (ch in value) {
            when (ch) {
                '"' -> sb.append("\\\"")
                '\\' -> sb.append("\\\\")
                '\b' -> sb.append("\\b")
                '\u000C' -> sb.append("\\f")
                '\n' -> sb.append("\\n")
                '\r' -> sb.append("\\r")
                '\t' -> sb.append("\\t")
                else -> if (ch.code < 0x20) {
                    sb.append("\\u%04x".format(Locale.ROOT, ch.code))
                } else {
                    sb.append(ch)
                }
            }
        }
        sb.append('"')
        return sb.toString()
    }

    // Strict RFC-8259 JSON object validator with bounded nesting depth so Kotlin
    // can embed the profile JSON verbatim under `"document"` without org.json
    // normalizing floats (e.g. 1.0 -> 1) or permitting non-standard JSON syntax.
    internal fun isValidJsonObject(text: String, maxDepth: Int = MAX_JSON_DEPTH): Boolean {
        val len = text.length
        var pos = 0

        fun skipWs() {
            while (pos < len) {
                when (text[pos]) {
                    ' ', '\t', '\r', '\n' -> pos++
                    else -> return
                }
            }
        }

        fun parseString(): Boolean {
            if (pos >= len || text[pos] != '"') return false
            pos++
            while (pos < len) {
                val ch = text[pos++]
                if (ch == '"') return true
                if (ch.code < 0x20) return false
                if (ch == '\\') {
                    if (pos >= len) return false
                    when (text[pos++]) {
                        '"', '\\', '/', 'b', 'f', 'n', 'r', 't' -> Unit
                        'u' -> {
                            if (pos + 4 > len) return false
                            for (i in 0 until 4) {
                                val h = text[pos++]
                                val isHex = h in '0'..'9' || h in 'a'..'f' || h in 'A'..'F'
                                if (!isHex) return false
                            }
                        }
                        else -> return false
                    }
                }
            }
            return false
        }

        fun parseNumber(): Boolean {
            val start = pos
            if (pos < len && text[pos] == '-') pos++
            if (pos >= len) return false
            if (text[pos] == '0') {
                pos++
            } else if (text[pos] in '1'..'9') {
                while (pos < len && text[pos] in '0'..'9') pos++
            } else {
                return false
            }
            if (pos < len && text[pos] == '.') {
                pos++
                val fracStart = pos
                while (pos < len && text[pos] in '0'..'9') pos++
                if (pos == fracStart) return false
            }
            if (pos < len && (text[pos] == 'e' || text[pos] == 'E')) {
                pos++
                if (pos < len && (text[pos] == '+' || text[pos] == '-')) pos++
                val expStart = pos
                while (pos < len && text[pos] in '0'..'9') pos++
                if (pos == expStart) return false
            }
            return pos > start
        }

        fun parseValue(depth: Int): Boolean {
            skipWs()
            if (pos >= len) return false
            return when (text[pos]) {
                '{' -> {
                    if (depth >= maxDepth) return false
                    pos++
                    skipWs()
                    if (pos < len && text[pos] == '}') {
                        pos++
                        return true
                    }
                    while (true) {
                        skipWs()
                        if (!parseString()) return false
                        skipWs()
                        if (pos >= len || text[pos] != ':') return false
                        pos++
                        if (!parseValue(depth + 1)) return false
                        skipWs()
                        if (pos >= len) return false
                        when (text[pos]) {
                            ',' -> pos++
                            '}' -> {
                                pos++
                                return true
                            }
                            else -> return false
                        }
                    }
                    false
                }
                '[' -> {
                    if (depth >= maxDepth) return false
                    pos++
                    skipWs()
                    if (pos < len && text[pos] == ']') {
                        pos++
                        return true
                    }
                    while (true) {
                        if (!parseValue(depth + 1)) return false
                        skipWs()
                        if (pos >= len) return false
                        when (text[pos]) {
                            ',' -> pos++
                            ']' -> {
                                pos++
                                return true
                            }
                            else -> return false
                        }
                    }
                    false
                }
                '"' -> parseString()
                't' -> if (text.regionMatches(pos, "true", 0, 4)) { pos += 4; true } else false
                'f' -> if (text.regionMatches(pos, "false", 0, 5)) { pos += 5; true } else false
                'n' -> if (text.regionMatches(pos, "null", 0, 4)) { pos += 4; true } else false
                '-', in '0'..'9' -> parseNumber()
                else -> false
            }
        }

        skipWs()
        if (pos >= len || text[pos] != '{') return false
        if (!parseValue(0)) return false
        skipWs()
        return pos == len
    }

    internal fun formatRequestEnvelopeJson(
        device: String,
        soc: String,
        ramTierGib: Int,
        modelId: String,
        quant: String,
        packageRevision: String,
        draftFile: String,
        documentJson: String?,
    ): String? {
        val trimmedDoc = documentJson?.trim()
        if (trimmedDoc != null && !isValidJsonObject(trimmedDoc)) {
            return null
        }
        val sb = StringBuilder(256 + (trimmedDoc?.length ?: 0))
        sb.append("{\"target\":{")
        sb.append("\"device\":").append(escapeJsonString(device)).append(',')
        sb.append("\"soc\":").append(escapeJsonString(soc)).append(',')
        sb.append("\"ram_tier_gib\":").append(ramTierGib).append(',')
        sb.append("\"model_id\":").append(escapeJsonString(modelId)).append(',')
        sb.append("\"quant\":").append(escapeJsonString(quant)).append(',')
        sb.append("\"package_revision\":").append(escapeJsonString(packageRevision))
        sb.append("},\"draft_file\":").append(escapeJsonString(draftFile))
        if (trimmedDoc != null) {
            sb.append(",\"document\":").append(trimmedDoc)
        }
        sb.append('}')
        return sb.toString()
    }

    private fun verifyRecord(record: TrustRecord, model: ModelInfo, root: File): Boolean {
        if (record.modelId != model.id || record.manifestName != model.bundleManifestFile) return false
        val required = requiredPaths(root, model) ?: return false
        val paths = record.files.mapTo(HashSet()) { it.path }
        if (paths.size != record.files.size || required.any { it !in paths }) return false
        return record.files.all { f ->
            val file = child(root, f.path)
            file != null && file.isFile && file.canRead() && file.length() == f.size && file.lastModified() == f.mtimeMs
        }
    }

    fun buildRequest(context: Context, model: ModelInfo, modelPath: String): String {
        return try {
            if (model.expertsDirectory == null || model.bundleManifestFile == null || model.quant.isBlank()) return ""
            val device = Build.DEVICE?.trim().orEmpty().ifEmpty { Build.PRODUCT?.trim().orEmpty() }
            val soc = (if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) Build.SOC_MODEL?.trim().orEmpty() else "")
                .ifEmpty { Build.HARDWARE?.trim().orEmpty() }
                .ifEmpty { Build.BOARD?.trim().orEmpty() }
            val am = context.getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager
            val mem = ActivityManager.MemoryInfo()
            am?.getMemoryInfo(mem)
            val ram = ramTierGib(mem.totalMem)
            if (device.isEmpty() || soc.isEmpty() || ram <= 0) return ""
            buildRequestFiles(
                model,
                modelPath,
                File(ModelStorage.modelDirFor(context, model)),
                ModelStorage.trustedPackageFile(context, model),
                ModelStorage.profileFile(context, model),
                device,
                soc,
                ram,
            )
        } catch (e: Exception) {
            Log.w(TAG, "Skipping MoE profile for ${model.id}: ${e.message}")
            ""
        }
    }

    internal fun buildRequestFiles(
        model: ModelInfo,
        modelPath: String,
        modelRoot: File,
        trustFile: File,
        profileFile: File,
        device: String,
        soc: String,
        ramTierGib: Int,
    ): String {
        val root = modelRoot.canonicalFile
        val main = File(modelPath).canonicalFile
        val mainRel = normalizeRelativePath(model.ggufFileName) ?: return ""
        val expectedMain = child(root, mainRel) ?: return ""
        if (main.path != expectedMain.path || !main.isFile || !main.canRead()) return ""
        val mainDir = main.parentFile ?: return ""
        val hasPrivate = profileFile.exists()
        val hasRuntime = File(mainDir, "runtime.json").isFile
        if (!hasPrivate && !hasRuntime) return ""
        val documentText = if (hasPrivate) readText(profileFile, MAX_PROFILE_BYTES) else null
        if (hasPrivate && documentText == null) {
            Log.w(TAG, "Skipping MoE profile for ${model.id}: unreadable or oversized file")
            return ""
        }
        val record = readTrust(trustFile)
        if (record == null || !verifyRecord(record, model, root)) {
            if (hasPrivate) Log.w(TAG, "Skipping MoE profile for ${model.id}: package verification unavailable")
            return ""
        }
        val draftPath = model.draftFileName?.let(::normalizeRelativePath)
        val draftFile = if (draftPath != null && record.files.any { it.path == draftPath }) {
            val draft = child(root, draftPath) ?: return ""
            if (draft.parentFile != mainDir) return ""
            draft.name
        } else {
            ""
        }
        val envelope = formatRequestEnvelopeJson(
            device = device,
            soc = soc,
            ramTierGib = ramTierGib,
            modelId = model.id,
            quant = model.quant,
            packageRevision = record.revision,
            draftFile = draftFile,
            documentJson = documentText,
        )
        if (envelope == null) {
            Log.w(TAG, "Skipping MoE profile for ${model.id}: malformed profile JSON")
            return ""
        }
        return envelope
    }
}
