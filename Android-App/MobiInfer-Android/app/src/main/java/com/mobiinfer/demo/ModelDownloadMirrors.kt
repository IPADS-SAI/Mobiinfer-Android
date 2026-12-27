package com.mobiinfer.demo

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import java.io.IOException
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

    private const val HF_BASE_PREFIX = "https://huggingface.co"
    private const val MS_BASE_PREFIX = "https://www.modelscope.cn/models"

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
    ): List<RemoteMirrorSource> = buildFileSourcesForPaths(
        msRepo = msRepo,
        msBranch = msBranch,
        msRelativePath = relativePath,
        hfRepo = hfRepo,
        hfBranch = hfBranch,
        hfRelativePath = relativePath,
        preferGlobal = preferGlobal,
    )

    /**
     * Same as [buildFileSources] but allows the ModelScope and HuggingFace
     * mirrors to use different in-repo paths for the same local artifact.
     */
    fun buildFileSourcesForPaths(
        msRepo: String?,
        msBranch: String = "master",
        msRelativePath: String,
        hfRepo: String?,
        hfBranch: String = "main",
        hfRelativePath: String,
        preferGlobal: Boolean,
    ): List<RemoteMirrorSource> {
        val hfEncodedPath = encodeRelativePath(hfRelativePath) ?: return emptyList()
        val msEncodedPath = encodeRelativePath(msRelativePath) ?: return emptyList()
        val hfUrl = buildHfUrl(hfRepo, hfBranch, hfEncodedPath)
        val msUrl = buildMsUrl(msRepo, msBranch, msEncodedPath)

        val ordered = if (preferGlobal) {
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

    private fun parseRepoOverride(value: String?, fallbackPath: String): Pair<String, String>? {
        val raw = value?.trim().orEmpty()
        if (raw.isEmpty()) return null
        val sep = raw.indexOf('|')
        val repo = (if (sep > 0) raw.substring(0, sep) else raw).trim()
        val path = (if (sep > 0) raw.substring(sep + 1) else fallbackPath).trim()
        if (repo.isEmpty() || path.isEmpty()) return null
        return repo to path
    }

    /**
     * Convenience overload taking a [ModelInfo] directly for bundle manifests,
     * bundle payload shards, supplemental drafts, and shared `extraFiles`.
     */
    fun buildModelFileSources(
        model: ModelInfo,
        relativePath: String,
        preferGlobal: Boolean,
        localName: String = relativePath,
    ): List<RemoteMirrorSource> {
        val hfOverride = parseRepoOverride(model.extraFileRepos[localName], relativePath)
        val msOverride = parseRepoOverride(model.extraFileMsRepos[localName], relativePath)
        if (hfOverride != null || msOverride != null) {
            return buildFileSourcesForPaths(
                msRepo = msOverride?.first,
                msBranch = "master",
                msRelativePath = msOverride?.second ?: relativePath,
                hfRepo = hfOverride?.first,
                hfBranch = "main",
                hfRelativePath = hfOverride?.second ?: relativePath,
                preferGlobal = preferGlobal,
            )
        }
        return buildFileSources(
            msRepo = model.msRepo,
            msBranch = model.msBranch,
            hfRepo = model.hfRepo,
            hfBranch = model.hfBranch,
            relativePath = relativePath,
            preferGlobal = preferGlobal,
        )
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

    internal fun buildHfUrl(repo: String?, branch: String, encodedRelativePath: String): String? {
        val cleanRepo = encodeRepoId(repo) ?: return null
        val cleanBranch = encodeRelativePath(branch.ifBlank { "main" }) ?: return null
        val url = "$HF_BASE_PREFIX/$cleanRepo/resolve/$cleanBranch/$encodedRelativePath"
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
