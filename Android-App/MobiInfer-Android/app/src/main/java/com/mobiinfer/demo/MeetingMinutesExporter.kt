package com.mobiinfer.demo

import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.os.Build
import android.os.PersistableBundle
import org.json.JSONArray
import org.json.JSONObject
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.PropertyResourceBundle

object MeetingMinutesExporter {
    enum class CallMode { VIDEO, VOICE, SCREEN_SHARE }

    data class Turn(
        val userText: String = "",
        val aiText: String = "",
        val toolSummaries: List<String> = emptyList(),
    )

    data class Session(
        val mode: CallMode,
        val durationMillis: Long,
        val timestampMillis: Long,
        val turns: List<Turn>,
    )

    internal fun boundedSession(session: Session): Session = session.copy(
        turns = session.turns.takeLast(48).map {
            it.copy(
                userText = truncateSurrogateSafe(it.userText, 600),
                aiText = truncateSurrogateSafe(it.aiText, 800),
                toolSummaries = it.toolSummaries.take(4).map { note -> truncateSurrogateSafe(note, 200) },
            )
        },
    )

    internal fun toJson(session: Session): JSONObject = JSONObject().apply {
        put("mode", session.mode.name)
        put("durationMs", session.durationMillis)
        put("startedAtMs", session.timestampMillis)
        put("turns", JSONArray().apply {
            boundedSession(session).turns.forEach { turn ->
                put(JSONObject().put("user", turn.userText).put("assistant", turn.aiText)
                    .put("tools", JSONArray(turn.toolSummaries)))
            }
        })
    }

    internal fun fromJson(value: JSONObject): Session? = runCatching {
        val turns = value.getJSONArray("turns")
        val transcript = (maxOf(0, turns.length() - 48) until turns.length()).mapNotNull { index ->
            val turn = turns.optJSONObject(index) ?: return@mapNotNull null
            val tools = turn.optJSONArray("tools")
            Turn(
                turn.optString("user"),
                turn.optString("assistant"),
                if (tools == null) emptyList() else (0 until minOf(4, tools.length())).map { tools.optString(it) },
            )
        }
        boundedSession(Session(CallMode.valueOf(value.getString("mode")), value.getLong("durationMs"),
            value.getLong("startedAtMs"), transcript))
    }.getOrNull()

    private val markdownSyntax = Regex("""[\\`*_\[\]<>#~|&]""")
    private val markdownLineMarker = Regex("""^(?:[-+=]+|\d+[.)])(?=\s|$)""")

    private val englishTemplates by lazy { loadTemplates("en") }
    private val chineseTemplates by lazy { loadTemplates("zh") }
    private val traditionalChineseTemplates by lazy { loadTemplates("zh-Hant") }
    private val germanTemplates by lazy { loadTemplates("de") }

    private fun loadTemplates(language: String): PropertyResourceBundle {
        val path = "/com/mobiinfer/demo/meeting-minutes-$language.properties"
        return checkNotNull(MeetingMinutesExporter::class.java.getResourceAsStream(path))
            .bufferedReader(Charsets.UTF_8)
            .use { PropertyResourceBundle(it) }
    }

    private fun templates(locale: Locale): PropertyResourceBundle = when (locale.language) {
        "de" -> germanTemplates
        "zh" -> if (locale.script == "Hant" ||
            (locale.script.isEmpty() && locale.country in setOf("TW", "HK", "MO"))
        ) traditionalChineseTemplates else chineseTemplates
        else -> englishTemplates
    }

    /** Formats the start timestamp in the local time zone and duration as HH:mm:ss. */
    fun buildMarkdown(session: Session, locale: Locale = Locale.SIMPLIFIED_CHINESE): String = buildString {
        val turns = boundedSession(session).turns
        val labels = templates(locale)
        val timestamp = SimpleDateFormat("yyyy-MM-dd HH:mm:ss Z", locale)
            .format(Date(session.timestampMillis))
        val seconds = session.durationMillis.coerceAtLeast(0) / 1000
        val duration = String.format(locale, "%02d:%02d:%02d", seconds / 3600, seconds / 60 % 60, seconds % 60)
        val mode = labels.getString(when (session.mode) {
            CallMode.VIDEO -> "mode.video"
            CallMode.VOICE -> "mode.voice"
            CallMode.SCREEN_SHARE -> "mode.screen"
        })

        appendLine("# " + labels.getString("title"))
        appendLine()
        appendLine("- " + labels.getString("started").format(locale, timestamp))
        appendLine("- " + labels.getString("mode").format(locale, mode))
        appendLine("- " + labels.getString("duration").format(locale, duration))
        appendLine()
        appendLine("## " + labels.getString("notes"))
        appendLine()
        var hasNotes = false
        turns.forEachIndexed { index, turn ->
            for (summary in turn.toolSummaries) {
                if (summary.isBlank()) continue
                val label = labels.getString("turn").format(locale, index + 1)
                appendLine("- **$label**")
                appendLine(escapeMarkdown(summary).prependIndent("  "))
                hasNotes = true
            }
        }
        if (!hasNotes) appendLine(labels.getString("notes.empty"))
        appendLine()
        appendLine("## " + labels.getString("transcript"))
        val userLabel = labels.getString("user")
        var hasTranscript = false
        turns.forEachIndexed { index, turn ->
            if (turn.userText.isBlank() && turn.aiText.isBlank()) return@forEachIndexed
            appendLine()
            appendLine("### " + labels.getString("turn").format(locale, index + 1))
            appendSpeaker(userLabel, turn.userText)
            appendSpeaker("AI", turn.aiText)
            hasTranscript = true
        }
        if (!hasTranscript) {
            appendLine()
            appendLine(labels.getString("transcript.empty"))
        }
    }

    fun buildLlmMinutesPrompt(session: Session, locale: Locale): String {
        val instruction = templates(locale).getString("instruction")
        val limited = boundedSession(session).let { it.copy(turns = it.turns.takeLast(12)) }
        val record = truncateSurrogateSafe(buildMarkdown(limited, locale), 24_000).trimEnd()
        val quotedRecord = record.lineSequence().joinToString("\n") { if (it.isEmpty()) ">" else "> $it" }
        return "$instruction\n\n$quotedRecord"
    }

    /** Returns false if the full export cannot be copied. */
    fun copyMarkdownToClipboard(context: Context, markdown: String): Boolean {
        // Leave room for parcel overhead under Binder's transaction limit.
        if (markdown.isBlank() || markdown.length > 180_000) return false
        return try {
            val clipboard = context.getSystemService(ClipboardManager::class.java) ?: return false
            val label = context.getString(R.string.omni_meeting_minutes_title)
            val clip = ClipData.newPlainText(label, markdown)
            if (Build.VERSION.SDK_INT >= 33) {
                clip.description.extras = PersistableBundle().apply {
                    putBoolean(android.content.ClipDescription.EXTRA_IS_SENSITIVE, true)
                }
            }
            clipboard.setPrimaryClip(clip)
            true
        } catch (_: RuntimeException) {
            false
        }
    }

    private fun StringBuilder.appendSpeaker(label: String, text: String) {
        if (text.isBlank()) return
        appendLine()
        appendLine("**$label**")
        appendLine()
        appendLine(escapeMarkdown(text))
    }

    private fun escapeMarkdown(text: String): String = text.trim().lineSequence().joinToString("\n") { line ->
        val escaped = markdownSyntax.replace(line.trimStart()) { "\\${it.value}" }
        markdownLineMarker.replace(escaped) { marker ->
            val value = marker.value
            if (value.first().isDigit()) {
                value.dropLast(1) + "\\" + value.last()
            } else {
                "\\$value"
            }
        }
    }
}
