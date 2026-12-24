package com.mobiinfer.demo

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import android.util.Log
import com.mobiinfer.demo.imagegen.ImagePromptMarker
import com.mobiinfer.demo.imagegen.ImageTool
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.SupervisorJob
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.util.UUID

/**
 * A single turn fed to [LlamaEngine.restoreConversation] when the user opens a
 * saved conversation. `imageUris` are SAF content:// references, re-read at
 * restore time; if a reference has gone stale that turn is replayed without
 * its picture.
 */
data class ChatHistoryTurn(
    val role: String,
    val text: String,
    val imageUris: List<String> = emptyList()
)

/** Provenance of a conversation's stored title. */
enum class ConversationTitleSource(val wire: String) {
    /** Empty placeholder; renders localized `R.string.default_conversation_title`. */
    UNTITLED("untitled"),
    /** Derived automatically from the first user turn (even if text equals `"新对话"`). */
    AUTO("auto"),
    /** Explicitly renamed by the user. */
    CUSTOM("custom"),
    /** Loaded from a pre-`titleSource` index entry with a non-placeholder title; preserved on append. */
    LEGACY("legacy");

    companion object {
        fun fromWire(value: String?): ConversationTitleSource? =
            entries.firstOrNull { it.wire == value }
    }
}

/** Lightweight list entry shown in the conversation drawer. */
data class ConversationMeta(
    val id: String,
    val title: String,
    val createdAt: Long,
    val updatedAt: Long,
    val titleSource: ConversationTitleSource = ConversationTitleSource.UNTITLED,
) {
    val customTitle: Boolean
        get() = titleSource == ConversationTitleSource.CUSTOM
}

/**
 * Disk-backed conversation history. Each conversation is a directory under
 * `filesDir/conversations/<id>/` holding a `messages.json`; an `index.json`
 * keeps the ordered list plus the currently-selected conversation. Messages are
 * serialized with org.json (no extra dependency). Image bitmaps are *not*
 * persisted - only the content-URI reference - and are re-decoded on load.
 */
object ConversationStore {

    private const val TAG = "ConversationStore"
    private const val DIR = "conversations"
    private const val INDEX_FILE = "index.json"
    private const val MESSAGES_FILE = "messages.json"
    // Language-neutral sentinel stored on disk for untitled conversations;
    // resolved to localized `R.string.default_conversation_title` at display time.
    private const val UNTITLED_SENTINEL = ""
    // Legacy Chinese default title written by earlier versions; treated as untitled
    // so existing empty chats localize cleanly after switching app language.
    private const val LEGACY_UNTITLED_TITLE = "\u65B0\u5BF9\u8BDD"
    private const val TITLE_MAX = 24
    private const val DECODE_MAX_DIM = 1024

    // Strict single-segment filename allowlist to prevent path traversal if an
    // external caller ever supplies a malformed conversation ID.
    private val VALID_ID_REGEX = Regex("^[A-Za-z0-9._-]{1,128}$")

    fun isValidConversationId(id: String?): Boolean {
        if (id.isNullOrEmpty() || id == "." || id == "..") return false
        return VALID_ID_REGEX.matches(id)
    }

    /**
     * Returns `true` when [meta] has no user-authored, legacy, or auto-derived
     * title and should render the localized default conversation title.
     */
    fun isUntitled(meta: ConversationMeta): Boolean =
        meta.titleSource == ConversationTitleSource.UNTITLED || meta.title.trim().isEmpty()

    /**
     * Resolves a stored [ConversationMeta.title] into user-visible text, mapping
     * untitled records to the localized [defaultTitle].
     */
    fun displayTitle(meta: ConversationMeta, defaultTitle: String): String =
        if (isUntitled(meta)) defaultTitle else meta.title.trim()

    fun displayTitle(
        storedTitle: String?,
        defaultTitle: String,
        titleSource: ConversationTitleSource = ConversationTitleSource.LEGACY,
    ): String {
        val trimmed = storedTitle?.trim().orEmpty()
        return if (titleSource == ConversationTitleSource.UNTITLED || trimmed.isEmpty()) {
            defaultTitle
        } else {
            trimmed
        }
    }

    internal fun resolveTitleOnSave(
        existing: ConversationMeta?,
        messages: List<ChatMessage>,
    ): Pair<String, ConversationTitleSource> {
        if (existing != null &&
            existing.titleSource != ConversationTitleSource.UNTITLED &&
            existing.title.isNotBlank()
        ) {
            return existing.title to existing.titleSource
        }
        val auto = autoTitle(messages)
        return if (auto != null) {
            auto to ConversationTitleSource.AUTO
        } else {
            UNTITLED_SENTINEL to ConversationTitleSource.UNTITLED
        }
    }

    internal fun parseStoredTitleSource(
        storedWire: String?,
        storedTitle: String,
        legacyCustomFlag: Boolean,
    ): ConversationTitleSource {
        ConversationTitleSource.fromWire(storedWire)?.let { return it }
        if (legacyCustomFlag && storedTitle.isNotBlank()) return ConversationTitleSource.CUSTOM
        val trimmed = storedTitle.trim()
        return if (trimmed.isEmpty() || trimmed == LEGACY_UNTITLED_TITLE) {
            ConversationTitleSource.UNTITLED
        } else {
            ConversationTitleSource.LEGACY
        }
    }

    /**
     * Single-lane FIFO dispatcher serializing all disk reads and writes on the
     * conversation store so an earlier save() can never overtake a subsequent
     * delete() or open() on multi-threaded Dispatchers.IO.
     */
    @OptIn(ExperimentalCoroutinesApi::class)
    val ioDispatcher = Dispatchers.IO.limitedParallelism(1)

    /**
     * Process-lived scope bound to [ioDispatcher] for fire-and-forget writes
     * (such as onStop() checkpoints) so immediate Activity destruction never
     * cancels an in-flight save mid-write.
     */
    val writeScope = CoroutineScope(SupervisorJob() + ioDispatcher)

    private fun root(context: Context): File = File(context.filesDir, DIR).apply { mkdirs() }

    private fun dirFor(context: Context, id: String): File {
        require(isValidConversationId(id)) { "Invalid conversation id" }
        val base = root(context).canonicalFile
        val candidate = File(base, id).canonicalFile
        require(candidate.parentFile == base) { "Conversation path escapes storage root" }
        return candidate
    }

    private fun messagesFile(context: Context, id: String): File = File(dirFor(context, id), MESSAGES_FILE)

    // ------------------------------------------------------------------ index

    private class Index(
        val conversations: MutableList<ConversationMeta>,
        var currentId: String?
    )

    // Parsed index, replaced on every write. list() and currentId() run on the
    // main thread and used to re-read and re-parse the whole file each time; a
    // rebuild over hundreds of directories made that visibly slow, and it could
    // happen on every call while the index was unreadable.
    @Volatile
    private var cachedIndex: Index? = null

    private fun loadIndex(context: Context): Index {
        cachedIndex?.let { return it }
        val parsed = parseIndex(context)
        cachedIndex = parsed
        return parsed
    }

    private fun parseIndex(context: Context): Index {
        val file = File(root(context), INDEX_FILE)
        val conversations = mutableListOf<ConversationMeta>()
        var currentId: String? = null
        if (file.exists()) {
            try {
                val json = JSONObject(file.readText())
                currentId = json.optString("current", null)?.takeIf { it.isNotBlank() }
                val arr = json.optJSONArray("conversations") ?: JSONArray()
                for (i in 0 until arr.length()) {
                    val o = arr.getJSONObject(i)
                    val id = o.getString("id")
                    if (!isValidConversationId(id)) continue
                    val rawTitle = o.optString("title", UNTITLED_SENTINEL)
                    val source = parseStoredTitleSource(
                        storedWire = o.optString("titleSource", "").takeIf { it.isNotEmpty() },
                        storedTitle = rawTitle,
                        legacyCustomFlag = o.optBoolean("customTitle", false),
                    )
                    conversations.add(
                        ConversationMeta(
                            id = id,
                            title = if (source == ConversationTitleSource.UNTITLED) UNTITLED_SENTINEL else rawTitle,
                            createdAt = o.optLong("createdAt"),
                            updatedAt = o.optLong("updatedAt"),
                            titleSource = source,
                        )
                    )
                }
            } catch (e: Exception) {
                // Do NOT treat an unreadable index as "no conversations". The
                // list is rewritten on the next save, so starting fresh here
                // permanently deletes every entry - which is exactly how the
                // drawer collapsed from 210 rows to 2 while all the data was
                // still on disk. Rebuild from the directories instead.
                Log.w(TAG, "Failed to read conversation index, rebuilding from disk", e)
                return rebuildIndex(context)
            }
        }
        return Index(conversations, currentId)
    }

    /**
     * Rebuilds the conversation list from the directories on disk.
     *
     * Every conversation is a directory with a messages.json, so the index is
     * only a cache of titles and timestamps. Used when it cannot be parsed, and
     * when the app finds entries on disk that the index does not know about -
     * a lost index must never lose the conversations themselves.
     */
    private fun rebuildIndex(context: Context): Index {
        val conversations = mutableListOf<ConversationMeta>()
        // listFiles() can throw (root missing, EACCES). Rebuilding is the
        // fallback for an unreadable INDEX, so it must not itself be the thing
        // that escapes: a throw here propagates into save()/setCurrentId() and
        // the turn that had already been written to messages.json never reaches
        // the index.
        val dirs = runCatching {
            root(context).listFiles()?.filter { it.isDirectory }.orEmpty()
        }.getOrDefault(emptyList())
        for (dir in dirs) {
            val messages = File(dir, MESSAGES_FILE)
            // isDirectory/exists/lastModified all touch the filesystem and can
            // throw; a single unreadable directory must not abort the rebuild
            // for every other conversation.
            if (runCatching { messages.exists() && messages.isFile }.getOrDefault(false).not()) continue
            var title = UNTITLED_SENTINEL
            var createdAt = runCatching { dir.lastModified() }.getOrDefault(0L)
            var updatedAt = createdAt
            runCatching {
                val arr = JSONArray(messages.readText())
                // The title is what the user said, not what the model answered.
                var firstText: String? = null
                for (i in 0 until arr.length()) {
                    val o = arr.optJSONObject(i) ?: continue
                    val text = o.optString("text", "").takeIf { it.isNotBlank() } ?: continue
                    if (firstText == null) firstText = text
                    if (o.optString("type") == "user") { firstText = text; break }
                }
                firstText?.let { title = it.lineSequence().first().take(TITLE_MAX).trim() }
                updatedAt = messages.lastModified()
            }
            conversations.add(
                ConversationMeta(
                    id = dir.name,
                    title = title,
                    createdAt = createdAt,
                    updatedAt = updatedAt,
                    titleSource = if (title.isBlank()) {
                        ConversationTitleSource.UNTITLED
                    } else {
                        ConversationTitleSource.AUTO
                    },
                )
            )
        }
        conversations.sortByDescending { it.updatedAt }
        Log.i(TAG, "Rebuilt conversation index from disk: ${conversations.size} conversation(s)")
        runCatching {
            CriticalLog.log("chat", "index rebuilt from disk: ${conversations.size} conversation(s)")
        }
        return Index(conversations, conversations.firstOrNull()?.id)
    }

    private fun saveIndex(context: Context, index: Index) {
        // Adoption pass: a conversation directory the list does not know about
        // is kept rather than dropped. The index only caches titles and times,
        // so a stale one must never delete conversations that still exist.
        val known = index.conversations.mapTo(HashSet()) { it.id }
        // Scanned on every save, not once per process. The earlier "once"
        // version was wrong in both directions: a healthy parse never set the
        // flag, so the FIRST save of each process still listed the whole
        // directory (the cost it meant to save), and after that no save ever
        // looked again - so a conversation whose entry was lost, and which the
        // user then saved, stayed invisible for the rest of the run.
        // save() runs on Dispatchers.IO, and the streaming path throttles to one
        // save per second, so this is one readdir plus a stat per conversation
        // directory per second - 251 on the test device. That is milliseconds
        // against the messages.json write that always precedes it, and the
        // exists() probe only runs for names the index does not know.
        val maybeLost = runCatching { root(context).listFiles() }.getOrNull()
            ?.filter { it.isDirectory && it.name !in known && File(it, MESSAGES_FILE).exists() }
            ?: emptyList()
        if (maybeLost.isNotEmpty()) {
            val adopted = rebuildIndex(context).conversations.filter { it.id !in known }
            index.conversations.addAll(adopted)
            index.conversations.sortByDescending { it.updatedAt }
            Log.i(TAG, "Adopted ${adopted.size} conversation(s) present on disk but missing from the index")
            // Guarded: this runs inside saveIndex(), before the index is
            // written, so a throwing logger would abort the save itself.
            runCatching {
                CriticalLog.log("chat", "index adopted ${adopted.size} orphaned conversation(s)")
            }
        }
        val arr = JSONArray()
        for (meta in index.conversations) {
            arr.put(
                JSONObject().apply {
                    put("id", meta.id)
                    put("title", meta.title)
                    put("createdAt", meta.createdAt)
                    put("updatedAt", meta.updatedAt)
                    put("titleSource", meta.titleSource.wire)
                }
            )
        }
        val json = JSONObject().apply {
            put("current", index.currentId ?: JSONObject.NULL)
            put("conversations", arr)
        }
        // Write to a sibling and rename: a process death or a kill in the
        // middle of a plain writeText() left a truncated index, and the next
        // launch then read it as "no conversations".
        val target = File(root(context), INDEX_FILE)
        val temp = File(root(context), "$INDEX_FILE.tmp")
        temp.writeText(json.toString())
        if (!temp.renameTo(target)) {
            // renameTo does not replace an existing file on every filesystem.
            target.delete()
            if (!temp.renameTo(target)) {
                Log.w(TAG, "Could not replace $INDEX_FILE atomically, writing in place")
                target.writeText(json.toString())
                temp.delete()
            }
        }
        // Adopted orphans were appended to this very object, so publishing it
        // keeps the cache identical to what just hit the disk.
        cachedIndex = index
    }

    // ------------------------------------------------------------------- api

    /** Conversation list, most-recently-updated first (createdAt as tie-break). */
    @Synchronized
    fun list(context: Context): List<ConversationMeta> =
        loadIndex(context).conversations.sortedWith(
            compareByDescending<ConversationMeta> { it.updatedAt }.thenByDescending { it.createdAt }
        )

    @Synchronized
    fun currentId(context: Context): String? = loadIndex(context).currentId

    @Synchronized
    fun setCurrentId(context: Context, id: String) {
        val index = loadIndex(context)
        index.currentId = id
        saveIndex(context, index)
    }

    /**
     * Returns the conversation to show on launch, creating a fresh one only when
     * there is nothing to resume.  If the saved `current` id is missing/stale we
     * fall back to the most recently updated conversation instead of silently
     * starting a new one on every restart.
     */
    @Synchronized
    fun ensureCurrent(context: Context): ConversationMeta {
        val index = loadIndex(context)
        val existing = index.currentId
            ?.takeIf { it.isNotBlank() }
            ?.let { id -> index.conversations.find { it.id == id } }
        if (existing != null) return existing

        val latest = index.conversations.maxByOrNull { it.updatedAt }
        if (latest != null) {
            index.currentId = latest.id
            saveIndex(context, index)
            return latest
        }
        return create(context)
    }

    /**
     * Generates a fresh transient conversation ID without touching disk or
     * acquiring the store lock. The backing directory is created lazily on
     * [save] once the conversation has content.
     */
    fun newDraftId(): String = UUID.randomUUID().toString()

    /**
     * Creates a transient "new conversation" draft.  It is intentionally NOT
     * added to the index yet: an empty conversation should never show up in
     * the history list.  It is promoted into the index by [save] once it has
     * real content.
     */
    @Synchronized
    fun create(context: Context): ConversationMeta {
        val now = System.currentTimeMillis()
        val meta = ConversationMeta(
            id = newDraftId(),
            title = UNTITLED_SENTINEL,
            createdAt = now,
            updatedAt = now
        )
        dirFor(context, meta.id).mkdirs()
        return meta
    }

    @Synchronized
    fun rename(context: Context, id: String, title: String) {
        val index = loadIndex(context)
        val i = index.conversations.indexOfFirst { it.id == id }
        if (i < 0) return
        val old = index.conversations[i]
        index.conversations[i] = old.copy(
            title = title,
            titleSource = ConversationTitleSource.CUSTOM,
        )
        saveIndex(context, index)
    }

    @Synchronized
    fun findMeta(context: Context, id: String?): ConversationMeta? {
        if (!isValidConversationId(id)) return null
        return loadIndex(context).conversations.firstOrNull { it.id == id }
    }

    @Synchronized
    fun delete(context: Context, id: String) {
        if (!isValidConversationId(id)) return
        val index = loadIndex(context)
        // Remove the directory FIRST. The index is only a cache and saveIndex()
        // adopts any directory it does not know about, so saving before the
        // delete meant a failed deleteRecursively() (partial removal, EACCES)
        // was immediately re-adopted and the conversation the user just deleted
        // reappeared in the drawer.
        val dir = dirFor(context, id)
        if (dir.exists() && !dir.deleteRecursively()) {
            // Still on disk: keep the entry, so the list matches what a restart
            // would show. This has to be decided BEFORE touching `index`:
            // loadIndex() hands back the cached object itself, so removing the
            // entry and then logging "kept" left the live cache without it and
            // the next saveIndex() persisted the loss.
            Log.w(TAG, "Could not delete conversation $id; keeping its index entry")
            runCatching {
                CriticalLog.log("chat", "delete failed for $id; entry kept")
            }
            return
        }
        // The directory is gone, so the operation has already happened; the
        // index must now follow it. If the write fails, roll the cache back:
        // otherwise the cache says "deleted" while the disk index still lists
        // the conversation, and the next launch shows a row that loads empty.
        val previous = index.conversations.toList()
        val previousCurrent = index.currentId
        index.conversations.removeAll { it.id == id }
        if (index.currentId == id) index.currentId = index.conversations.firstOrNull()?.id
        runCatching { saveIndex(context, index) }.onFailure { e ->
            index.conversations.clear()
            index.conversations.addAll(previous)
            index.currentId = previousCurrent
            Log.e(TAG, "Deleted $id but could not persist the index", e)
            runCatching {
                CriticalLog.log("chat", "delete of $id: index write failed, cache rolled back")
            }
        }
    }

    @Synchronized
    fun load(context: Context, id: String): MutableList<ChatMessage> {
        val file = messagesFile(context, id)
        val out = mutableListOf<ChatMessage>()
        if (!file.exists()) return out
        try {
            val arr = JSONArray(file.readText())
            for (i in 0 until arr.length()) {
                val o = arr.getJSONObject(i)
                when (o.optString("type")) {
                    "user" -> {
                        val uri = o.optString("imageUri", null)
                        out.add(
                            ChatMessage.UserMessage(
                                id = o.getLong("id"),
                                text = o.optString("text", ""),
                                imageBitmap = uri?.let { decodeBitmap(context, it) },
                                imageInfo = o.optString("imageInfo", null),
                                isVideo = o.optBoolean("isVideo", false),
                                imageUri = uri,
                                isImagePrompt = o.optBoolean("isImagePrompt", false),
                                documentName = o.optString("documentName", "").takeIf { it.isNotBlank() },
                                documentMeta = o.optString("documentMeta", "").takeIf { it.isNotBlank() },
                                promptText = o.optString("promptText", "").takeIf { it.isNotBlank() },
                                excludeFromHistory = o.optBoolean("excludeFromHistory", false)
                            )
                        )
                    }
                    "ai" -> {
                        val metrics = o.optJSONObject("metrics")?.let { m ->
                            InferenceMetrics(
                                imageProcessingMs = if (m.has("imgMs")) m.getLong("imgMs") else null,
                                prefillTokensPerSecond = if (m.has("prefillTps")) m.getDouble("prefillTps") else null,
                                decodeTokensPerSecond = if (m.has("decodeTps")) m.getDouble("decodeTps") else null,
                                totalMs = m.optLong("totalMs")
                            )
                        }
                        out.add(
                            ChatMessage.AiMessage(
                                id = o.getLong("id"),
                                text = o.optString("text", ""),
                                metrics = metrics,
                                status = o.optString("status", "").takeIf { it.isNotBlank() }
                            )
                        )
                    }
                    "image" -> {
                        val pngPath = o.optString("pngPath", "").takeIf { it.isNotBlank() }
                        // Drop results whose file was cleaned up so the cell
                        // never shows a permanently blank frame.
                        if (pngPath == null || File(pngPath).exists()) {
                            out.add(
                                ChatMessage.ImageResult(
                                    id = o.getLong("id"),
                                    prompt = o.optString("prompt", ""),
                                    pngPath = pngPath,
                                    paramsText = o.optString("params", "").takeIf { it.isNotBlank() },
                                    elapsedMs = if (o.has("elapsedMs")) o.getLong("elapsedMs") else null
                                )
                            )
                        }
                    }
                }
            }
        } catch (e: Exception) {
            Log.w(TAG, "Failed to read conversation $id", e)
        }
        return out
    }

    /** Persists the conversation (UI-only cards are skipped) and rolls the title forward. */
    @Synchronized
    fun save(context: Context, id: String, messages: List<ChatMessage>) {
        val arr = JSONArray()
        for (m in messages) {
            when (m) {
                is ChatMessage.UserMessage -> arr.put(
                    JSONObject().apply {
                        put("type", "user")
                        put("id", m.id)
                        put("text", m.text)
                        m.imageInfo?.let { put("imageInfo", it) }
                        put("isVideo", m.isVideo)
                        m.imageUri?.let { put("imageUri", it) }
                        if (m.isImagePrompt) put("isImagePrompt", true)
                        m.documentName?.let { put("documentName", it) }
                        m.documentMeta?.let { put("documentMeta", it) }
                        m.promptText?.let { put("promptText", it) }
                        if (m.excludeFromHistory) put("excludeFromHistory", true)
                    }
                )
                is ChatMessage.AiMessage -> {
                    // Never persist the transient "model loading" placeholder:
                    // it would reappear as an empty assistant bubble on restart.
                    if (!m.isLoadingPlaceholder) {
                        arr.put(
                            JSONObject().apply {
                                put("type", "ai")
                                put("id", m.id)
                                put("text", m.text)
                                if (!m.isGenerating && !m.status.isNullOrBlank()) {
                                    put("status", m.status)
                                }
                                m.metrics?.let { mt ->
                                    put("metrics", JSONObject().apply {
                                        mt.imageProcessingMs?.let { put("imgMs", it) }
                                        mt.prefillTokensPerSecond?.let { put("prefillTps", it) }
                                        mt.decodeTokensPerSecond?.let { put("decodeTps", it) }
                                        put("totalMs", mt.totalMs)
                                    })
                                }
                            }
                        )
                    }
                }
                is ChatMessage.ImageResult -> {
                    // Only persist finished results; an in-flight generation has
                    // no file yet and would come back as a blank frame.
                    if (!m.isGenerating && m.pngPath != null) {
                        arr.put(
                            JSONObject().apply {
                                put("type", "image")
                                put("id", m.id)
                                put("prompt", m.prompt)
                                put("pngPath", m.pngPath)
                                m.paramsText?.let { put("params", it) }
                                m.elapsedMs?.let { put("elapsedMs", it) }
                            }
                        )
                    }
                }
                else -> Unit
            }
        }
        // A brand-new conversation is a transient draft until it actually has
        // content (a user turn or a real assistant reply).  Empty "new chat"
        // entries must never appear in the history list.
        val hasContent = messages.any { m ->
            (m is ChatMessage.UserMessage && (m.text.isNotBlank() || m.imageUri != null || m.documentName != null)) ||
            (m is ChatMessage.AiMessage && !m.isLoadingPlaceholder && m.text.isNotBlank()) ||
            (m is ChatMessage.ImageResult && !m.isGenerating && m.pngPath != null) ||
            (m is ChatMessage.UserMessage && m.isImagePrompt)
        }
        if (!hasContent) return

        dirFor(context, id).mkdirs()
        val file = messagesFile(context, id)
        val newJson = arr.toString()
        val index = loadIndex(context)
        val i = index.conversations.indexOfFirst { it.id == id }

        // Merely switching / opening a conversation persists it without any
        // content change.  Don't rewrite or bump updatedAt then.
        val previous = if (file.exists()) runCatching { file.readText() }.getOrNull() else null
        if (previous == newJson && i >= 0) return
        file.writeText(newJson)

        val existing = index.conversations.getOrNull(i)
        val (title, titleSource) = resolveTitleOnSave(existing, messages)
        val now = System.currentTimeMillis()
        if (i >= 0) {
            index.conversations[i] = index.conversations[i].copy(
                title = title,
                updatedAt = now,
                titleSource = titleSource,
            )
        } else {
            index.conversations.add(
                ConversationMeta(
                    id = id,
                    title = title,
                    createdAt = now,
                    updatedAt = now,
                    titleSource = titleSource,
                )
            )
        }
        index.currentId = id
        saveIndex(context, index)
    }

    /** First user line, trimmed - used as the drawer label. Null if none yet. */
    fun autoTitle(messages: List<ChatMessage>): String? {
        val first = messages.firstOrNull {
            it is ChatMessage.UserMessage && (it.text.isNotBlank() || !it.documentName.isNullOrBlank())
        } as? ChatMessage.UserMessage ?: return null
        val raw = first.text.ifBlank { first.documentName.orEmpty() }
        val clean = raw.replace('\n', ' ').trim()
        return if (clean.length <= TITLE_MAX) clean else clean.substring(0, TITLE_MAX) + "…"
    }

    /** Every generated PNG referenced by any saved conversation. */
    fun allImagePaths(context: Context): Set<String> {
        val paths = mutableSetOf<String>()
        for (meta in list(context)) {
            messagesFile(context, meta.id).takeIf { it.exists() }?.let { file ->
                runCatching {
                    val arr = JSONArray(file.readText())
                    for (i in 0 until arr.length()) {
                        val o = arr.getJSONObject(i)
                        if (o.optString("type") == "image") {
                            o.optString("pngPath", "").takeIf { it.isNotBlank() }?.let { paths.add(it) }
                        }
                    }
                }.onFailure { Log.w(TAG, "Failed to scan images of ${meta.id}", it) }
            }
        }
        return paths
    }

    /** Persisted turns, in order, for context replay on conversation switch. */
    fun toHistoryTurns(messages: List<ChatMessage>): List<ChatHistoryTurn> {
        val turns = mutableListOf<ChatHistoryTurn>()
        // Prompt of the picture that was just drawn, so the assistant turn that
        // follows it can mention what it produced.
        var previousImagePrompt: String? = null
        // Set when the picture turn above was just emitted, so the assistant
        // sentence that follows merges into it instead of starting a new turn.
        var pendingDrawnPrompt: String? = null
        // Set when a failed/overflowed UserMessage is skipped via excludeFromHistory
        // so its immediately following partial AiMessage is also skipped instead of
        // creating consecutive assistant turns.
        var skipFollowingAi = false
        for (m in messages) {
            when (m) {
                is ChatMessage.UserMessage -> {
                    if (m.excludeFromHistory) {
                        skipFollowingAi = true
                        continue
                    }
                    skipFollowingAi = false
                    // A user bubble may be a pure image turn (empty text); the
                    // model still needs a non-empty content string there.
                    // Document turns keep their compact question in `text` and
                    // store the full XML-wrapped payload in `promptText`.
                    val text = m.promptText ?: m.text.ifBlank { if (m.imageUri != null) "" else "" }
                    turns.add(
                        ChatHistoryTurn(
                            role = "user",
                            text = text,
                            imageUris = m.imageUri?.let { listOf(it) } ?: emptyList()
                        )
                    )
                    // Text-to-image turns: the picture was not drawn by the
                    // LLM, so tell it what happened instead of leaving a
                    // question that looks answered only by the next turn. The
                    // image path rides in the marker so the replay can use the
                    // file name (and therefore find the PNG again).
                    if (m.isImagePrompt) {
                        // Home-screen image mode: the picture was not drawn by
                        // the model, so replay it as a completed generate_image
                        // call rather than as a raw prompt. The \uE000 sentinel
                        // means nothing to the native side - it would reach the
                        // model as a stray control character glued to the text.
                        previousImagePrompt = text
                        turns.add(
                            ChatHistoryTurn(
                                role = "assistant",
                                text = ImagePromptMarker.toolRecord(text)
                            )
                        )
                    }
                }
                is ChatMessage.AiMessage -> {
                    if (skipFollowingAi) {
                        skipFollowingAi = false
                        continue
                    }
                    if (m.text.isNotBlank() && !m.isLoadingPlaceholder) {
                        val drawnPrompt = pendingDrawnPrompt
                        if (drawnPrompt != null) {
                            // Fold the sentence into the picture turn that was
                            // just emitted, keeping one assistant turn.
                            // The record is wrapped in \u0001 markers, so append
                            // after the closing one without an extra space: the
                            // native parser must see exactly the JSON object
                            // between the markers, and anything glued to it -
                            // even whitespace - changes what it has to accept.
                            val last = turns.lastOrNull()
                            if (last != null && last.role == "assistant") {
                                turns[turns.size - 1] = last.copy(
                                    text = last.text + m.text
                                )
                            } else {
                                turns.add(ChatHistoryTurn(role = "assistant", text = m.text))
                            }
                            pendingDrawnPrompt = null
                        } else {
                            turns.add(ChatHistoryTurn(role = "assistant", text = m.text))
                        }
                        previousImagePrompt = null
                    }
                }
                // Image results never enter the LLM context: they belong to the
                // text-to-image engine, which is a separate native stack. While
                // in image mode the chat model is not even loaded.
                is ChatMessage.ImageResult -> {
                    // A finished picture is the assistant's answer to the turn
                    // above it. Omitting it made the model replay its own
                    // request with no reply and conclude it cannot draw;
                    // narrating it in extra prose made it treat the topic as
                    // closed. Recording it as the plain answer to that request
                    // is what keeps later prompts calling the tool.
                    if (!m.isGenerating && m.pngPath != null && previousImagePrompt == null) {
                        // The native side turns this record into a real
                        // generate_image call + result. Without it the model
                        // replays "user asked for a picture" with a plain
                        // sentence as the answer and stops calling the tool.
                        turns.add(
                            ChatHistoryTurn(
                                role = "assistant",
                                text = ImagePromptMarker.toolRecord(m.prompt)
                            )
                        )
                        pendingDrawnPrompt = m.prompt
                    }
                }
                else -> Unit
            }
        }
        return turns
    }

    private fun decodeBitmap(context: Context, uriString: String): Bitmap? = try {
        val uri = Uri.parse(uriString)
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        context.contentResolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, bounds) }
        var sample = 1
        while (bounds.outWidth / (sample * 2) >= DECODE_MAX_DIM || bounds.outHeight / (sample * 2) >= DECODE_MAX_DIM) {
            sample *= 2
        }
        val opts = BitmapFactory.Options().apply { inSampleSize = sample }
        context.contentResolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, opts) }
    } catch (e: Exception) {
        Log.w(TAG, "Failed to decode image URI: $uriString", e)
        null
    }
}
