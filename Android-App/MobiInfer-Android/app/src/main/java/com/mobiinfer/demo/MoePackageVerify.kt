package com.mobiinfer.demo

import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.charset.CodingErrorAction
import java.security.MessageDigest
import java.util.Locale

/**
 * Read-only Android package identity and expert manifest verification helpers.
 *
 * Enforces the same strict relative POSIX shard path rules as native
 * `llama_moe::valid_shard_path()` and canonical path-component containment so
 * untrusted manifests or symlinks can never escape the model directory.
 */
internal object MoePackageVerify {
    const val PROFILE_VERSION = 1
    private const val MAX_EXPERT_MANIFEST_BYTES = 8 * 1024 * 1024
    private const val GIB = 1L shl 30
    private val HEX64 = Regex("^[0-9a-f]{64}$")
    private val ROUTED_FAMILIES = setOf(
        "ffn_gate_exps",
        "ffn_up_exps",
        "ffn_down_exps",
        "ffn_gate_up_exps",
    )

    /** Rounds total physical RAM bytes up to the nearest GiB tier (0 when unknown/non-positive). */
    fun ramTierGib(totalMemBytes: Long): Int {
        if (totalMemBytes <= 0L) return 0
        val gib = 1L + (totalMemBytes - 1L) / GIB
        return gib.coerceAtMost(Int.MAX_VALUE.toLong()).toInt()
    }

    /**
     * Strictly validates a relative POSIX shard path matching native
     * `llama_moe::valid_shard_path()`: rejects empty strings, leading/trailing/
     * repeated `/`, backslashes, embedded NUL, and `.` / `..` path segments.
     */
    fun validShardPath(raw: String): String? {
        if (raw.isEmpty() || raw.startsWith('/') || raw.contains('\\') || raw.contains('\u0000')) {
            return null
        }
        val parts = raw.split('/')
        if (parts.any { it.isEmpty() || it == "." || it == ".." }) {
            return null
        }
        return raw
    }

    /**
     * Normalizes a SHA256SUMS-style relative manifest path (allowing a single
     * leading `./` prefix as emitted by `sha256sum`), while still strictly
     * rejecting backslashes, absolute paths, NUL bytes, empty segments, and
     * `.` / `..` segments.
     */
    fun normalizeManifestPath(raw: String): String? {
        val trimmed = if (raw.startsWith("./")) raw.substring(2) else raw
        return validShardPath(trimmed)
    }

    /**
     * Computes the deterministic SHA-256 package revision over sorted,
     * deduplicated `(sha256, relativePath)` pairs. Returns null if the list is
     * empty, any hash is not 64 hex chars, any path is unsafe, or duplicate
     * paths disagree on their hash.
     */
    fun computePackageRevision(entries: List<Pair<String, String>>): String? {
        if (entries.isEmpty()) return null
        val sorted = sortedMapOf<String, String>()
        for ((shaRaw, pathRaw) in entries) {
            val sha = shaRaw.lowercase(Locale.ROOT)
            if (!HEX64.matches(sha)) return null
            val path = normalizeManifestPath(pathRaw) ?: return null
            val prev = sorted[path]
            if (prev != null && prev != sha) return null
            sorted[path] = sha
        }
        if (sorted.isEmpty()) return null
        val canonicalText = buildString {
            for ((path, sha) in sorted) {
                append(sha).append("  ").append(path).append('\n')
            }
        }
        return MessageDigest.getInstance("SHA-256")
            .digest(canonicalText.toByteArray(Charsets.UTF_8))
            .joinToString("") { "%02x".format(Locale.ROOT, it) }
    }

    /**
     * Resolves a validated relative path under [modelRoot] and verifies via
     * canonical path-component containment that it does not escape [modelRoot]
     * (including through symlinks or prefix-colliding sibling directories).
     */
    fun resolveContainedChild(modelRoot: File, relativePath: String): File? {
        val safeRel = validShardPath(relativePath) ?: return null
        return try {
            val rootPath = modelRoot.canonicalFile.toPath()
            val candidatePath = File(modelRoot.canonicalFile, safeRel).canonicalFile.toPath()
            if (candidatePath == rootPath || !candidatePath.startsWith(rootPath)) {
                null
            } else {
                candidatePath.toFile()
            }
        } catch (_: Exception) {
            null
        }
    }

    /**
     * Derives the required relative expert files (`manifest.json` + every
     * unique routed shard) from `(tensorFamily, repackedFile)` entries.
     */
    fun extractExpertShardPaths(
        expertsDirectory: String,
        entries: List<Pair<String, String>>,
    ): List<String>? {
        val dir = validShardPath(expertsDirectory) ?: return null
        val paths = linkedSetOf("$dir/manifest.json")
        for ((family, rawShard) in entries) {
            if (family !in ROUTED_FAMILIES) continue
            val shard = validShardPath(rawShard) ?: return null
            paths.add("$dir/$shard")
        }
        return paths.toList().takeIf { it.size > 1 }
    }

    /**
     * Read-only inspection of `experts/manifest.json` under [modelRoot] using
     * strict UTF-8 decoding and a hard 8 MiB size cap.
     */
    fun extractExpertShardPathsFromDisk(modelRoot: File, expertsDirectory: String): List<String>? {
        val dir = validShardPath(expertsDirectory) ?: return null
        val manifest = resolveContainedChild(modelRoot, "$dir/manifest.json") ?: return null
        val text = readBoundedUtf8(manifest, MAX_EXPERT_MANIFEST_BYTES) ?: return null
        return try {
            val items = JSONObject(text).opt("entries") as? JSONArray ?: return null
            val entries = ArrayList<Pair<String, String>>(items.length())
            for (i in 0 until items.length()) {
                val item = items.opt(i) as? JSONObject ?: return null
                val family = item.opt("tensor_family") as? String ?: return null
                if (family !in ROUTED_FAMILIES) continue
                val shard = item.opt("repacked_file") as? String ?: return null
                entries.add(family to shard)
            }
            extractExpertShardPaths(dir, entries)
        } catch (_: Exception) {
            null
        }
    }

    /**
     * Returns the first missing, escaping, non-regular, unreadable, or 0-byte
     * file in [relativePaths] under [modelRoot], or null when all files pass.
     */
    fun findMissingPackageFile(modelRoot: File, relativePaths: List<String>): File? {
        val rootCanonical = try {
            modelRoot.canonicalFile
        } catch (_: Exception) {
            return modelRoot
        }
        for (rel in relativePaths) {
            val safeRel = validShardPath(rel) ?: return File(rootCanonical, rel)
            val candidate = resolveContainedChild(rootCanonical, safeRel)
                ?: return File(rootCanonical, safeRel)
            if (!candidate.isFile || !candidate.canRead() || candidate.length() <= 0L) {
                return candidate
            }
        }
        return null
    }

    private fun readBoundedUtf8(file: File, maxBytes: Int): String? {
        if (!file.isFile || !file.canRead()) return null
        val size = file.length()
        if (size <= 0L || size > maxBytes.toLong()) return null
        return try {
            val bytes = FileInputStream(file).use { input ->
                val out = ByteArray(size.toInt())
                var offset = 0
                while (offset < out.size) {
                    val n = input.read(out, offset, out.size - offset)
                    if (n < 0) return null
                    offset += n
                }
                if (input.read() != -1) return null
                out
            }
            Charsets.UTF_8.newDecoder()
                .onMalformedInput(CodingErrorAction.REPORT)
                .onUnmappableCharacter(CodingErrorAction.REPORT)
                .decode(ByteBuffer.wrap(bytes))
                .toString()
        } catch (_: Exception) {
            null
        }
    }
}
