package com.mobiinfer.demo

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.media.ExifInterface
import android.net.Uri
import android.os.Build
import android.system.Os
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
import java.io.IOException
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
    val imageUris: List<String> = emptyList(),
    val toolCallId: String? = null,
    val toolName: String? = null,
    val reasoningContent: String? = null,
    val structuredToolCalls: List<LocalServerChatClient.ToolCall>? = null,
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
        if (id.isNullOrEmpty() || id == "." || id == ".." || id == INDEX_FILE || id == "$INDEX_FILE.tmp") return false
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

    private fun root(context: Context): File? = runCatching {
        val base = File(context.filesDir.canonicalFile, DIR)
        base.takeIf { (it.isDirectory || it.mkdir()) && it.canonicalFile == it }
    }.getOrNull()

    // The parent is already canonical. Check identity, not just the parent:
    // an alias of another conversation in the same root is unsafe too.
    private fun conversationDirectory(base: File, id: String, create: Boolean = false): File? {
        if (!isValidConversationId(id)) return null
        return runCatching {
            val dir = File(base, id)
            dir.takeIf { (it.isDirectory || (create && it.mkdir())) && it.canonicalFile == it }
        }.getOrNull()
    }

    private fun regularFile(dir: File, name: String): File? = runCatching {
        File(dir, name).takeIf { it.isFile && it.canonicalFile == it }
    }.getOrNull()

    internal fun storedMessages(base: File, id: String): File? =
        conversationDirectory(base, id)?.let { regularFile(it, MESSAGES_FILE) }

    internal fun unindexedMessages(base: File, known: Set<String>): List<File> =
        runCatching { base.list() }.getOrNull().orEmpty().mapNotNull { id ->
            if (id in known) null else storedMessages(base, id)
        }

    // Never follow a stale or dangling symlink by opening the destination
    // for writing. Stage in the store root so an interrupted write cannot
    // leave extra children that block deletion of the conversation.
    private fun replaceFile(base: File, target: File, text: String) {
        val temp = File.createTempFile("store-", ".tmp", base)
        try {
            temp.writeText(text)
            if (!temp.renameTo(target)) throw java.io.IOException("Cannot replace ${target.name}")
        } finally {
            temp.delete()
        }
    }

    internal fun deleteDirectory(base: File, id: String): Boolean {
        if (!isValidConversationId(id)) return false
        val dir = conversationDirectory(base, id) ?: return false
        // Only messages.json belongs to this store. Never traverse nested
        // directories or remove unrelated files when storage is damaged.
        val names = dir.list() ?: return false
        if (names.isNotEmpty()) {
            if (names.singleOrNull() != MESSAGES_FILE) return false
            val messages = regularFile(dir, MESSAGES_FILE) ?: return false
            if (!messages.delete()) return false
        }
        return dir.delete()
    }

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
        val base = root(context) ?: return Index(mutableListOf(), null)
        return loadIndexFromRoot(base)
    }

    @Synchronized
    private fun loadIndexFromRoot(base: File): Index {
        cachedIndex?.let { return it }
        val parsed = parseIndexFromRoot(base)
        cachedIndex = parsed
        return parsed
    }

    // Mutations stay private until the atomic index rename succeeds.
    private fun editableIndex(context: Context): Index = loadIndex(context).let {
        Index(it.conversations.toMutableList(), it.currentId)
    }

    private fun parseIndexFromRoot(base: File): Index {
        val file = regularFile(base, INDEX_FILE) ?: return rebuildIndex(base)
        val conversations = mutableListOf<ConversationMeta>()
        val currentId: String?
        try {
            val json = JSONObject(file.readText())
            currentId = json.optString("current", null)?.takeIf { it.isNotBlank() }
            val arr = json.optJSONArray("conversations") ?: JSONArray()
            for (i in 0 until arr.length()) {
                val o = arr.getJSONObject(i)
                val id = o.getString("id")
                if (storedMessages(base, id) == null) continue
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
            return rebuildIndex(base)
        }
        return Index(conversations, currentId?.takeIf { id -> conversations.any { it.id == id } })
    }

    /**
     * Rebuilds the conversation list from the directories on disk.
     *
     * Every conversation is a directory with a messages.json, so the index is
     * only a cache of titles and timestamps. Used when it cannot be parsed, and
     * when the app finds entries on disk that the index does not know about -
     * a lost index must never lose the conversations themselves.
     */
    private fun rebuildIndex(base: File): Index {
        val conversations = mutableListOf<ConversationMeta>()
        for (messages in unindexedMessages(base, emptySet())) {
            val dir = messages.parentFile ?: continue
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
                firstText?.let { title = truncateSurrogateSafe(it.lineSequence().first(), TITLE_MAX).trim() }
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
        runCatching {
            Log.i(TAG, "Rebuilt conversation index from disk: ${conversations.size} conversation(s)")
        }
        runCatching {
            CriticalLog.log("chat", "index rebuilt from disk: ${conversations.size} conversation(s)")
        }
        return Index(conversations, conversations.firstOrNull()?.id)
    }

    private fun writableRoot(context: Context): File =
        root(context) ?: throw IOException("Conversation storage unavailable")

    private fun saveIndex(context: Context, index: Index) {
        val base = writableRoot(context)
        // Revalidate cached entries as well as directories discovered after startup.
        index.conversations.removeAll { storedMessages(base, it.id) == null }
        val known = index.conversations.mapTo(HashSet()) { it.id }
        if (unindexedMessages(base, known).isNotEmpty()) {
            val adopted = rebuildIndex(base).conversations.filter { it.id !in known }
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
        index.currentId = index.currentId?.takeIf { id -> index.conversations.any { it.id == id } }
        val json = JSONObject().apply {
            put("current", index.currentId ?: JSONObject.NULL)
            put("conversations", arr)
        }
        // Write to a sibling and rename: a process death or a kill in the
        // middle of a plain writeText() left a truncated index, and the next
        // launch then read it as "no conversations".
        replaceFile(base, File(base, INDEX_FILE), json.toString())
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
        if (storedMessages(writableRoot(context), id) == null) return
        val index = editableIndex(context)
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
        val index = editableIndex(context)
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
        root(context)?.let { conversationDirectory(it, meta.id, create = true) }
        return meta
    }

    @Synchronized
    fun rename(context: Context, id: String, title: String) {
        val index = editableIndex(context)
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
    internal fun findMetaInRoot(base: File, id: String?): ConversationMeta? {
        if (!isValidConversationId(id)) return null
        return loadIndexFromRoot(base).conversations.firstOrNull { it.id == id }
    }

    @Synchronized
    internal fun invalidateIndexCacheForTest() {
        cachedIndex = null
    }

    @Synchronized
    fun delete(context: Context, id: String) {
        if (!isValidConversationId(id)) return
        if (deleteAll(context, setOf(id)).isNotEmpty()) throw IOException("Cannot delete conversation")
    }

    /** Removes the selected conversations and returns the IDs that could not be deleted. */
    @Synchronized
    fun deleteAll(context: Context, ids: Set<String>): Set<String> {
        if (ids.isEmpty()) return emptySet()
        val index = editableIndex(context)
        // Remove the directory FIRST. The index is only a cache and saveIndex()
        // adopts any directory it does not know about, so saving before the
        // delete meant a failed deletion (partial removal, EACCES)
        // was immediately re-adopted and the conversation the user just deleted
        // reappeared in the drawer.
        val base = writableRoot(context)
        val failed = ids.filterTo(mutableSetOf()) { !deleteDirectory(base, it) }
        index.conversations.removeAll { it.id in ids && it.id !in failed }
        if (index.currentId in ids && index.currentId !in failed) {
            index.currentId = index.conversations.firstOrNull()?.id
        }
        // The directory is already gone. A failed index write must not revive
        // the old entry. Reparse against disk on the next read in that case.
        cachedIndex = null
        saveIndex(context, index)
        return failed
    }

    fun load(context: Context, id: String): MutableList<ChatMessage> =
        loadOrNull(context, id) ?: mutableListOf()

    // Callers that may persist the result must distinguish a valid empty chat
    // from a failed read. Never return a successfully decoded prefix on error.
    internal fun loadOrNull(context: Context, id: String): MutableList<ChatMessage>? =
        loadForDisplay(context, id)?.rows

    internal data class FileVersion(
        val device: Long, val inode: Long, val size: Long,
        val modifiedSeconds: Long, val modifiedNanos: Long,
        val changedSeconds: Long, val changedNanos: Long,
    )

    private fun fileVersion(file: File): FileVersion? {
        // Saves replace the inode. Check both timestamps for in-place changes too.
        if (Build.VERSION.SDK_INT < 27) return null
        return runCatching {
            val stat = Os.stat(file.path)
            if (stat.st_ino == 0L || (stat.st_mtim.tv_nsec == 0L && stat.st_ctim.tv_nsec == 0L)) return null
            FileVersion(stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtim.tv_sec, stat.st_mtim.tv_nsec,
                stat.st_ctim.tv_sec, stat.st_ctim.tv_nsec)
        }.getOrNull()
    }

    internal class DisplayLoad(val rows: MutableList<ChatMessage>, val version: FileVersion?) {
        fun reusableRows(current: FileVersion?): List<ChatMessage>? {
            if (version == null || current != version) return null
            // A generated PNG can disappear independently of messages.json.
            if (rows.any { it is ChatMessage.ImageResult && it.pngPath != null && !File(it.pngPath).isFile }) return null
            return rows
        }
    }

    @Synchronized
    internal fun loadForDisplay(context: Context, id: String): DisplayLoad? {
        val file = storedMessages(root(context) ?: return null, id) ?: return null
        val before = fileVersion(file)
        var complete = true
        val rows = readMessages(file, onMissingImage = { complete = false }) { decodeBitmap(context, it) } ?: return null
        return DisplayLoad(rows, before?.takeIf { complete && it == fileVersion(file) })
    }

    @Synchronized
    internal fun loadForReplay(context: Context, id: String, loaded: DisplayLoad?): List<ChatMessage>? {
        val file = storedMessages(root(context) ?: return null, id) ?: return null
        return loaded?.reusableRows(fileVersion(file)) ?: readMessages(file)
    }

    internal fun readMessages(
        file: File,
        onMissingImage: () -> Unit = {},
        decode: (String) -> Bitmap? = { null },
    ): MutableList<ChatMessage>? {
        val out = mutableListOf<ChatMessage>()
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
                                imageBitmap = uri?.let(decode),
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
                                totalMs = m.optLong("totalMs"),
                                prefillTokens = if (m.has("prefillTok")) m.getInt("prefillTok") else null,
                                decodeTokens = if (m.has("decodeTok")) m.getInt("decodeTok") else null,
                                contextUsedTokens = if (m.has("ctxUsed")) m.getInt("ctxUsed") else null,
                                contextLimitTokens = if (m.has("ctxLimit")) m.getInt("ctxLimit") else null,
                                contextFoldSavedTokens = if (m.has("foldSavedTok")) m.getInt("foldSavedTok") else null,
                            )
                        }
                        out.add(
                            ChatMessage.AiMessage(
                                id = o.getLong("id"),
                                text = o.optString("text", ""),
                                metrics = metrics,
                                status = o.optString("status", "").takeIf { it.isNotBlank() },
                                replyComplete = o.opt("replyComplete") == true,
                                callRecap = o.optJSONObject("callRecap")?.let(MeetingMinutesExporter::fromJson),
                            )
                        )
                    }
                    "image" -> imageResultFromJson(o)?.let(out::add) ?: onMissingImage()
                    else -> throw IOException("Unknown conversation item type")
                }
            }
        } catch (e: Exception) {
            Log.w(TAG, "Failed to read conversation ${file.parentFile?.name}", e)
            return null
        }
        return out
    }

    internal fun imageResultFromJson(o: JSONObject): ChatMessage.ImageResult? {
        // optBoolean/optLong coerce strings and silently invent false/zero.
        // Treat corrupt optional fields as unknown without losing other turns.
        fun text(key: String) = (o.opt(key) as? String)?.takeIf { it.isNotBlank() }
        fun nonNegativeLong(key: String): Long? = when (val value = o.opt(key)) {
            is Int -> value.toLong()
            is Long -> value
            else -> null
        }?.takeIf { it >= 0 }

        val pngPath = text("pngPath")
        if (pngPath != null && !File(pngPath).isFile) return null
        return ChatMessage.ImageResult(
            id = o.getLong("id"),
            prompt = text("prompt").orEmpty(),
            pngPath = pngPath,
            paramsText = text("params"),
            elapsedMs = nonNegativeLong("elapsedMs"),
            requestedByModel = o.opt("requestedByModel") as? Boolean,
            seedUsed = nonNegativeLong("seedUsed"),
            imageModelName = text("imageModelName"),
            imageModelId = text("imageModelId"),
        )
    }

    internal fun hasPersistableContent(messages: List<ChatMessage>): Boolean {
        // A brand-new conversation is a transient draft until it actually has
        // content (a user turn or a real assistant reply).  Empty "new chat"
        // entries must never appear in the history list.
        return messages.any { m ->
            (m is ChatMessage.UserMessage && (m.text.isNotBlank() || m.imageUri != null || m.documentName != null)) ||
            (m is ChatMessage.AiMessage && !m.isLoadingPlaceholder && m.text.isNotBlank()) ||
            (m is ChatMessage.ImageResult && !m.isGenerating && m.pngPath != null) ||
            (m is ChatMessage.UserMessage && m.isImagePrompt)
        }
    }

    /**
     * Adds a completed draw from a detached Activity to the latest saved messages.
     * The original conversation must still exist, and the selected chat stays as it was.
     */
    @Synchronized
    internal fun appendDetachedImageResult(
        context: Context,
        id: String,
        result: ChatMessage.ImageResult,
        beforeAiId: Long?,
    ) {
        appendDetachedImageResult(root(context) ?: return, id, result, beforeAiId)
    }

    internal fun appendDetachedImageResult(
        base: File,
        id: String,
        result: ChatMessage.ImageResult,
        beforeAiId: Long? = null,
    ) {
        val pngPath = result.pngPath ?: return
        val file = storedMessages(base, id) ?: return
        val messages = JSONArray(file.readText())
        val ids = HashSet<Long>(messages.length())
        var insertAt = messages.length()
        for (i in 0 until messages.length()) {
            val message = messages.getJSONObject(i)
            if (message.optString("type") == "image" && message.optString("pngPath") == pngPath) return
            val messageId = message.getLong("id")
            ids.add(messageId)
            // Match the foreground order only when the exact tool reply survived.
            if (result.requestedByModel == true && beforeAiId == messageId && message.optString("type") == "ai") {
                insertAt = i
            }
        }

        // The unsaved placeholder ID may have been handed out again after recreation.
        for (i in messages.length() downTo insertAt + 1) messages.put(i, messages.get(i - 1))
        messages.put(insertAt, imageResultJson(result.copy(id = availableMessageId(result.id, ids))))
        replaceFile(base, file, messages.toString())
    }

    internal fun availableMessageId(preferred: Long, used: Set<Long>): Long {
        if (preferred !in used) return preferred
        val highest = used.max()
        return if (highest < Long.MAX_VALUE) highest + 1 else (1L..Long.MAX_VALUE).first { it !in used }
    }

    internal fun imageResultJson(result: ChatMessage.ImageResult): JSONObject = JSONObject().apply {
        put("type", "image")
        put("id", result.id)
        put("prompt", result.prompt)
        put("pngPath", result.pngPath)
        result.paramsText?.let { put("params", it) }
        result.elapsedMs?.let { put("elapsedMs", it) }
        result.requestedByModel?.let { put("requestedByModel", it) }
        result.seedUsed?.let { put("seedUsed", it) }
        result.imageModelName?.let { put("imageModelName", it) }
        result.imageModelId?.let { put("imageModelId", it) }
    }

    internal fun messagesJson(messages: List<ChatMessage>): JSONArray {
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
                                if (m.hasCompletedReply()) put("replyComplete", true)
                                m.callRecap?.let { put("callRecap", MeetingMinutesExporter.toJson(it)) }
                                if (!m.isGenerating && !m.status.isNullOrBlank()) {
                                    put("status", m.status)
                                }
                                m.metrics?.let { mt ->
                                    put("metrics", JSONObject().apply {
                                        mt.imageProcessingMs?.let { put("imgMs", it) }
                                        mt.prefillTokensPerSecond?.let { put("prefillTps", it) }
                                        mt.decodeTokensPerSecond?.let { put("decodeTps", it) }
                                        put("totalMs", mt.totalMs)
                                        mt.prefillTokens?.let { put("prefillTok", it) }
                                        mt.decodeTokens?.let { put("decodeTok", it) }
                                        mt.contextUsedTokens?.let { put("ctxUsed", it) }
                                        mt.contextLimitTokens?.let { put("ctxLimit", it) }
                                        mt.contextFoldSavedTokens?.let { put("foldSavedTok", it) }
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
                        arr.put(imageResultJson(m))
                    }
                }
                else -> Unit
            }
        }
        return arr
    }

    /** Persists the conversation (UI-only cards are skipped) and rolls the title forward. */
    @Synchronized
    fun save(context: Context, id: String, messages: List<ChatMessage>) {
        if (!hasPersistableContent(messages)) return
        val arr = messagesJson(messages)
        val base = writableRoot(context)
        val dir = conversationDirectory(base, id, create = true) ?: throw IOException("Invalid conversation directory")
        val file = regularFile(dir, MESSAGES_FILE)
        if (file == null && File(dir, MESSAGES_FILE).exists()) throw IOException("Invalid messages file")
        val newJson = arr.toString()
        val index = editableIndex(context)
        val i = index.conversations.indexOfFirst { it.id == id }

        // Merely switching / opening a conversation persists it without any
        // content change.  Don't rewrite or bump updatedAt then.
        val previous = file?.readText()
        if (previous == newJson && i >= 0) return
        replaceFile(base, File(dir, MESSAGES_FILE), newJson)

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

    internal fun formatAutoTitle(raw: String): String {
        val clean = raw.replace('\n', ' ').trim()
        return if (clean.length <= TITLE_MAX) clean else truncateSurrogateSafe(clean, TITLE_MAX) + "…"
    }

    internal fun resolveRefreshedAutoTitle(
        existing: ConversationMeta,
        messages: List<ChatMessage>,
        previousPlaceholderText: String,
    ): String? {
        if (existing.titleSource != ConversationTitleSource.AUTO) return null
        val trimmedPlaceholder = previousPlaceholderText.trim()
        if (trimmedPlaceholder.isEmpty()) return null
        val expectedOld = formatAutoTitle(trimmedPlaceholder)
        if (existing.title != expectedOld && existing.title != trimmedPlaceholder) return null
        val nextTitle = autoTitle(messages) ?: return null
        return nextTitle.takeIf { it != existing.title }
    }

    /**
     * Updates an auto-derived conversation title after a generic call turn placeholder
     * is replaced in-place by transcribed speech. Never modifies a user-renamed title.
     */
    @Synchronized
    fun refreshAutoTitleIfPlaceholder(
        context: Context,
        id: String,
        messages: List<ChatMessage>,
        previousPlaceholderText: String,
    ): Boolean {
        if (!isValidConversationId(id)) return false
        val index = editableIndex(context)
        val i = index.conversations.indexOfFirst { it.id == id }
        if (i < 0) return false
        val existing = index.conversations[i]
        val nextTitle = resolveRefreshedAutoTitle(existing, messages, previousPlaceholderText) ?: return false
        index.conversations[i] = existing.copy(title = nextTitle)
        saveIndex(context, index)
        return true
    }

    /** First user line, trimmed - used as the drawer label. Null if none yet. */
    fun autoTitle(messages: List<ChatMessage>): String? {
        val first = messages.firstOrNull {
            it is ChatMessage.UserMessage && (it.text.isNotBlank() || !it.documentName.isNullOrBlank())
        } as? ChatMessage.UserMessage ?: return null
        val raw = first.text.ifBlank { first.documentName.orEmpty() }
        return formatAutoTitle(raw)
    }

    /** Every generated PNG referenced by any saved conversation. */
    fun allImagePaths(context: Context): Set<String> {
        val paths = mutableSetOf<String>()
        val base = root(context) ?: return paths
        for (meta in list(context)) {
            storedMessages(base, meta.id)?.let { file ->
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
                    // A previous image can only own the assistant response in its own turn.
                    previousImagePrompt = null
                    pendingDrawnPrompt = null
                    if (m.excludeFromHistory) {
                        skipFollowingAi = true
                        continue
                    }
                    skipFollowingAi = false
                    // A user bubble may be a pure image turn (empty text); the
                    // model still needs a non-empty content string there.
                    // Document turns keep their compact question in `text` and
                    // store the full XML-wrapped payload in `promptText`.
                    val text = m.promptText ?: m.text
                    // Video prefill uses live frame embeddings. The persisted URI points to
                    // the source video for display and cannot be fed back as an image.
                    if (m.isVideo && text.isBlank()) continue
                    turns.add(
                        ChatHistoryTurn(
                            role = "user",
                            text = text,
                            imageUris = m.imageUri?.takeUnless { m.isVideo }?.let(::listOf) ?: emptyList()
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
                    if (m.callRecap != null) continue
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
                    // Explicit direct draws were already recorded by isImagePrompt.
                    // Reseeding adds a display row only, even after unrelated turns.
                    // Unknown legacy sources retain the historical replay behavior.
                    if (!m.isGenerating && m.pngPath != null && m.requestedByModel != false && previousImagePrompt == null) {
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

    internal fun decodeBitmap(context: Context, uriString: String): Bitmap? = try {
        val uri = Uri.parse(uriString)
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        context.contentResolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, bounds) }
        var sample = 1
        while (bounds.outWidth / (sample * 2) >= DECODE_MAX_DIM || bounds.outHeight / (sample * 2) >= DECODE_MAX_DIM) {
            sample *= 2
        }
        val opts = BitmapFactory.Options().apply { inSampleSize = sample }
        context.contentResolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, opts) }
            ?.let { MediaAttachmentHelper.applyExifOrientation(it, readExifOrientation(context, uri)) }
    } catch (e: Exception) {
        Log.w(TAG, "Failed to decode image URI: $uriString", e)
        null
    }

    // The sent bubble and the model input were upright; show the reopened photo the same way.
    private fun readExifOrientation(context: Context, uri: Uri): Int = try {
        context.contentResolver.openInputStream(uri)?.use {
            ExifInterface(it).getAttributeInt(ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL)
        } ?: ExifInterface.ORIENTATION_NORMAL
    } catch (e: Exception) {
        ExifInterface.ORIENTATION_NORMAL
    }
}
