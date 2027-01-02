package com.mobiinfer.demo

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import java.io.IOException
import java.net.URI
import java.util.Locale

/**
 * One validated HTTPS download mirror candidate for a model artifact
 * (bundle manifest, bundle shard, supplemental draft, extra shared file,
 * or primary GGUF/mmproj/acoustic file).
 */
data class RemoteMirrorSource(
    val label: String,
    val url: String,
)

/**
 * Pure-Kotlin builder for dual-source HuggingFace + ModelScope model download
 * URLs with China-vs-overseas ordering, strict HTTPS validation, RFC-3986 path
 * segment encoding, and zero-duplicate guarantees.
 */
object ModelDownloadMirrors {

    const val LABEL_HUGGINGFACE = "HuggingFace"
    const val LABEL_MODELSCOPE = "ModelScope"

    const val OFFICIAL_HF_BASE_URL = "https://huggingface.co"
    const val HF_MIRROR_PRESET_URL = "https://hf-mirror.com"
    private const val MS_BASE_PREFIX = "https://www.modelscope.cn/models"
    private val manifestSeparator = Regex("""\s+""")
    private val sha256Hex = Regex("[0-9a-fA-F]{64}")

    /**
     * Returns `true` when overseas/global mirror ordering (`HuggingFace` before
     * `ModelScope`) should be preferred over domestic (`ModelScope` before
     * `HuggingFace`), delegating to the same locale/timezone heuristic used by
     * OTA manifest failover.
     */
    fun shouldPreferGlobal(languageTag: String?, timeZoneId: String?): Boolean =
        !ApkMirrorSelector.isLikelyChinaLocaleOrTimezone(languageTag, timeZoneId)

    /**
     * Builds ordered, deduplicated, validated HTTPS mirror URLs for a single
     * repository file ([relativePath]) across optional [msRepo] and [hfRepo].
     *
     * - When both repos are configured:
     *   - [hfMirrorUrl] set to a custom HTTPS mirror -> `[HuggingFace (mirror), ModelScope]`
     *     (ModelDownloader then uses ordered failover for HF-mirror-backed files so
     *     downloads prefer the mirror and only fall back to ModelScope on failure)
     *   - [preferGlobal] == `true`  -> `[HuggingFace, ModelScope]`
     *   - [preferGlobal] == `false` -> `[ModelScope, HuggingFace]`
     * - When only one repo is configured -> returns that single mirror cleanly.
     * - Rejects blank, traversal (`..`), control-char, or non-HTTPS URLs.
     */
    fun buildFileSources(
        msRepo: String?,
        msBranch: String = "master",
        hfRepo: String?,
        hfBranch: String = "main",
        relativePath: String,
        preferGlobal: Boolean,
        hfMirrorUrl: String? = null,
        hfRelativePath: String = relativePath,
    ): List<RemoteMirrorSource> {
        val encodedMsPath = encodeRelativePath(relativePath) ?: return emptyList()
        val encodedHfPath = if (hfRelativePath == relativePath) encodedMsPath
        else encodeRelativePath(hfRelativePath) ?: return emptyList()
        val customMirrorBase = sanitizeHfMirrorUrl(hfMirrorUrl)
        val hfBaseUrl = customMirrorBase.ifEmpty { OFFICIAL_HF_BASE_URL }
        val hfUrl = buildHfUrl(hfRepo, hfBranch, encodedHfPath, hfBaseUrl)
        val msUrl = buildMsUrl(msRepo, msBranch, encodedMsPath)

        val ordered = if (preferGlobal || customMirrorBase.isNotEmpty()) {
            listOfNotNull(
                hfUrl?.let { RemoteMirrorSource(LABEL_HUGGINGFACE, it) },
                msUrl?.let { RemoteMirrorSource(LABEL_MODELSCOPE, it) },
            )
        } else {
            listOfNotNull(
                msUrl?.let { RemoteMirrorSource(LABEL_MODELSCOPE, it) },
                hfUrl?.let { RemoteMirrorSource(LABEL_HUGGINGFACE, it) },
            )
        }

        val seenUrls = LinkedHashSet<String>()
        val deduped = mutableListOf<RemoteMirrorSource>()
        for (source in ordered) {
            if (ApkMirrorSelector.isSafeHttpsUrl(source.url) && seenUrls.add(source.url)) {
                deduped += source
            }
        }
        return deduped
    }

    /**
     * Convenience overload taking a [ModelInfo] directly for bundle manifests,
     * bundle payload shards, supplemental drafts, and shared `extraFiles`.
     */
    fun buildModelFileSources(
        model: ModelInfo,
        relativePath: String,
        preferGlobal: Boolean,
        hfMirrorUrl: String? = null,
    ): List<RemoteMirrorSource> = buildFileSources(
        msRepo = model.msRepo,
        msBranch = model.msBranch,
        hfRepo = model.hfRepo,
        hfBranch = model.hfBranch,
        relativePath = relativePath,
        preferGlobal = preferGlobal,
        hfMirrorUrl = hfMirrorUrl,
        hfRelativePath = model.hfRemotePathFor(relativePath),
    )

    /**
     * Normalizes checksum manifest entries from either HuggingFace or
     * ModelScope into canonical local bundle paths, scopes downloads to
     * tier weights + declared [ModelInfo.bundleSidecars] when configured
     * (injecting shared sidecars missing from per-tier HF manifests and
     * dropping redundant backups/docs from ModelScope manifests), and
     * defers [deferManifestPath] until after its payload files.
     */
    internal fun resolveBundleEntries(
        model: ModelInfo,
        rawEntries: List<Pair<String, String>>,
        winningSourceLabel: String,
        deferManifestPath: String? = model.expertsDirectory?.let { "$it/manifest.json" },
    ): List<Pair<String, String>> {
        val normalizedByPath = linkedMapOf<String, String>()
        for ((shaRaw, rawPath) in rawEntries) {
            val sha = shaRaw.lowercase(Locale.ROOT)
            val localPath = if (winningSourceLabel == LABEL_HUGGINGFACE) {
                model.localPathForHfManifestEntry(rawPath)
            } else {
                rawPath
            }
            val prev = normalizedByPath[localPath]
            require(prev == null || prev == sha) { "Conflicting SHA-256 entries for $localPath" }
            normalizedByPath[localPath] = sha
        }

        val expertsPrefix = model.expertsDirectory?.let { "$it/" }
        val selectedEntries: List<Pair<String, String>> = if (model.bundleSidecars.isNotEmpty()) {
            val tierEntries = normalizedByPath.entries.filter { (path, _) ->
                path == model.ggufFileName || (expertsPrefix != null && path.startsWith(expertsPrefix))
            }
            require(tierEntries.isNotEmpty()) { "Bundle manifest contains no tier weights for ${model.id}" }

            val merged = linkedMapOf<String, String>()
            for ((path, sha) in tierEntries) {
                merged[path] = sha
            }
            require(merged.containsKey(model.ggufFileName)) {
                "Bundle manifest missing trunk GGUF ${model.ggufFileName} for ${model.id}"
            }
            if (expertsPrefix != null) {
                val expertsManifest = "${expertsPrefix}manifest.json"
                require(merged.containsKey(expertsManifest)) {
                    "Bundle manifest missing experts manifest $expertsManifest for ${model.id}"
                }
            }
            for (sidecar in model.bundleSidecars) {
                val sha = sidecar.sha256?.lowercase(Locale.ROOT) ?: normalizedByPath[sidecar.path]
                require(sha != null && sha256Hex.matches(sha)) {
                    "Missing pinned SHA-256 for bundle sidecar ${sidecar.path}"
                }
                merged[sidecar.path] = sha
            }
            merged.map { (path, sha) -> sha to path }
        } else {
            require(normalizedByPath.containsKey(model.ggufFileName)) {
                "Bundle manifest missing trunk GGUF ${model.ggufFileName} for ${model.id}"
            }
            if (expertsPrefix != null) {
                val expertsManifest = "${expertsPrefix}manifest.json"
                require(normalizedByPath.containsKey(expertsManifest)) {
                    "Bundle manifest missing experts manifest $expertsManifest for ${model.id}"
                }
            }
            normalizedByPath.map { (path, sha) -> sha to path }
        }

        val supplementalDraft = model.supplementalDraftSha256?.let {
            it to requireNotNull(model.draftFileName)
        }
        val hostedEntries = selectedEntries.filterNot { it.second == supplementalDraft?.second }
        return hostedEntries.filterNot { it.second == deferManifestPath } +
            hostedEntries.filter { it.second == deferManifestPath } +
            listOfNotNull(supplementalDraft)
    }

    internal fun parseChecksumManifest(lines: Sequence<String>): List<Pair<String, String>> {
        val entries = linkedMapOf<String, String>()
        for (raw in lines) {
            val line = raw.trim()
            if (line.isEmpty()) continue
            val fields = line.split(manifestSeparator, limit = 2)
            require(fields.size == 2 && sha256Hex.matches(fields[0])) { "Invalid checksum manifest entry" }
            val rawPath = fields[1].removePrefix("*")
            val path = MoePackageVerify.normalizeManifestPath(rawPath)
            require(path != null && path == path.trim() && encodeRelativePath(path) != null) { "Invalid checksum manifest path: $rawPath" }
            val digest = fields[0].lowercase(Locale.ROOT)
            val previous = entries[path]
            require(previous == null || previous == digest) { "Conflicting SHA-256 entries for $path" }
            entries[path] = digest
        }
        require(entries.isNotEmpty()) { "Checksum manifest has no entries" }
        return entries.map { (path, sha) -> sha to path }
    }

    /**
     * Tries each ordered manifest mirror source sequentially until one yields
     * a non-empty parsed checksum manifest. Rethrows [CancellationException]
     * immediately; throws the last error (with prior causes suppressed) if all
     * mirrors fail.
     */
    internal suspend fun <T> fetchWithFailover(
        sources: List<RemoteMirrorSource>,
        fetcher: suspend (RemoteMirrorSource) -> List<T>,
        onMirrorFailure: (RemoteMirrorSource, Exception) -> Unit = { _, _ -> },
    ): Pair<RemoteMirrorSource, List<T>> {
        require(sources.isNotEmpty()) { "No mirror sources configured" }
        var lastError: Exception? = null
        val priorErrors = mutableListOf<Exception>()
        for (source in sources) {
            currentCoroutineContext().ensureActive()
            try {
                val entries = fetcher(source)
                if (entries.isEmpty()) {
                    throw IOException("Empty manifest from ${source.label}: ${source.url}")
                }
                return source to entries
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                onMirrorFailure(source, e)
                lastError?.let { priorErrors += it }
                lastError = e
            }
        }
        val finalError = lastError ?: IOException("All manifest mirrors failed")
        for (prior in priorErrors) {
            if (prior !== finalError) {
                finalError.addSuppressed(prior)
            }
        }
        throw finalError
    }

    /**
     * Strictly validates a user-supplied custom Hugging Face mirror base URL
     * and normalizes it to `https://host[:port][/prefix]` (no trailing slash).
     * Returns `null` for blank, non-HTTPS, credential-bearing, query/fragment,
     * backslash, or `.`/`..` traversal inputs.
     */
    fun normalizeCustomHfBaseUrl(raw: String?): String? {
        val trimmed = raw?.trim().orEmpty()
        if (trimmed.isEmpty() || '\\' in trimmed) return null
        if (trimmed.any { it.isWhitespace() || it.code <= 0x1F || it.code == 0x7F }) return null
        if (!ApkMirrorSelector.isSafeHttpsUrl(trimmed)) return null
        val uri = try {
            URI(trimmed)
        } catch (_: Exception) {
            return null
        }
        if (uri.rawQuery != null || uri.rawFragment != null) return null
        val authority = uri.rawAuthority?.takeIf { it.isNotBlank() } ?: return null
        val rawPath = uri.rawPath.orEmpty().trimEnd('/')
        if (rawPath.isNotEmpty()) {
            val segments = rawPath.removePrefix("/").split('/')
            if (segments.any(::isUnsafePathSegment)) return null
        }
        val normalized = "https://$authority$rawPath"
        if (normalized.equals(OFFICIAL_HF_BASE_URL, ignoreCase = true)) return OFFICIAL_HF_BASE_URL
        return normalized.takeIf { ApkMirrorSelector.isSafeHttpsUrl(it) }
    }

    /**
     * Returns a sanitized custom HF mirror base URL for persistence, or `""`
     * when official `huggingface.co` should be used. Invalid stored values fail
     * safe to `""` (official).
     */
    fun sanitizeHfMirrorUrl(raw: String?): String {
        val normalized = normalizeCustomHfBaseUrl(raw) ?: return ""
        return if (normalized.equals(OFFICIAL_HF_BASE_URL, ignoreCase = true)) "" else normalized
    }

    /**
     * Rewrites the origin of an official `https://huggingface.co/...` URL to the
     * configured custom HF mirror, preserving its path suffix. Non-HF or blank
     * mirror inputs leave [rawUrl] unchanged.
     */
    fun rewriteHfUrlOrigin(rawUrl: String?, hfMirrorUrl: String?): String? {
        if (rawUrl == null) return null
        val mirrorBase = sanitizeHfMirrorUrl(hfMirrorUrl)
        if (mirrorBase.isEmpty()) return rawUrl
        val officialPrefix = "$OFFICIAL_HF_BASE_URL/"
        return if (rawUrl.startsWith(officialPrefix)) {
            "$mirrorBase/${rawUrl.removePrefix(officialPrefix)}"
        } else {
            rawUrl
        }
    }

    /**
     * Returns `true` when a custom HF mirror is configured and at least one of
     * [sourceUrls] points to that mirror endpoint. Callers use this to switch
     * multi-source body downloads from parallel racing to ordered failover so
     * the configured mirror is actually used for all HF-backed models.
     */
    fun shouldPrioritizeMirrorSources(hfMirrorUrl: String?, sourceUrls: List<String>): Boolean {
        val mirrorBase = sanitizeHfMirrorUrl(hfMirrorUrl)
        if (mirrorBase.isEmpty()) return false
        val prefix = "$mirrorBase/"
        return sourceUrls.any { it.startsWith(prefix) }
    }

    private fun isUnsafePathSegment(segment: String): Boolean {
        if (segment.isEmpty() || segment == "." || segment == ".." || '\\' in segment) return true
        val decodedDots = segment.replace(Regex("(?i)%2e"), ".")
        return decodedDots == "." || decodedDots == ".."
    }

    internal fun buildHfUrl(
        repo: String?,
        branch: String,
        encodedRelativePath: String,
        hfBaseUrl: String = OFFICIAL_HF_BASE_URL,
    ): String? {
        val cleanRepo = encodeRepoId(repo) ?: return null
        val cleanBranch = encodeRelativePath(branch.ifBlank { "main" }) ?: return null
        val base = sanitizeHfMirrorUrl(hfBaseUrl).ifEmpty { OFFICIAL_HF_BASE_URL }
        val url = "$base/$cleanRepo/resolve/$cleanBranch/$encodedRelativePath"
        return url.takeIf { ApkMirrorSelector.isSafeHttpsUrl(it) }
    }

    internal fun buildMsUrl(repo: String?, branch: String, encodedRelativePath: String): String? {
        val cleanRepo = encodeRepoId(repo) ?: return null
        val cleanBranch = encodeRelativePath(branch.ifBlank { "master" }) ?: return null
        val url = "$MS_BASE_PREFIX/$cleanRepo/resolve/$cleanBranch/$encodedRelativePath"
        return url.takeIf { ApkMirrorSelector.isSafeHttpsUrl(it) }
    }

    private fun encodeRepoId(rawRepo: String?): String? {
        val trimmed = rawRepo?.trim()?.trim('/') ?: return null
        if (trimmed.isEmpty()) return null
        val encoded = encodeRelativePath(trimmed) ?: return null
        // Repo identifiers are owner/name (at least 2 non-empty segments).
        if ('/' !in encoded) return null
        return encoded
    }

    internal fun encodeRelativePath(rawPath: String): String? {
        val trimmed = rawPath.trim().trimStart('/')
        if (trimmed.isEmpty()) return null
        if (trimmed.any { it.code <= 0x1F || it.code == 0x7F }) return null
        val rawSegments = trimmed.split('/')
        val encodedSegments = ArrayList<String>(rawSegments.size)
        for (segment in rawSegments) {
            if (segment.isEmpty() || segment == "." || segment == "..") return null
            encodedSegments += percentEncodeSegment(segment)
        }
        return encodedSegments.joinToString("/")
    }

    /**
     * RFC 3986 path-segment percent encoding: preserves unreserved characters
     * (`A-Z`, `a-z`, `0-9`, `-`, `.`, `_`, `~`) and percent-encodes UTF-8 bytes
     * of everything else using uppercase hex (spaces become `%20`, never `+`).
     */
    private fun percentEncodeSegment(segment: String): String {
        val bytes = segment.toByteArray(Charsets.UTF_8)
        val out = StringBuilder(bytes.size)
        for (b in bytes) {
            val code = b.toInt() and 0xFF
            val unreserved = (code in 'A'.code..'Z'.code) ||
                (code in 'a'.code..'z'.code) ||
                (code in '0'.code..'9'.code) ||
                code == '-'.code ||
                code == '.'.code ||
                code == '_'.code ||
                code == '~'.code
            if (unreserved) {
                out.append(code.toChar())
            } else {
                out.append('%')
                out.append("%02X".format(Locale.ROOT, code))
            }
        }
        return out.toString()
    }
}
