package com.mobiinfer.demo

import android.content.Context
import java.util.Locale

data class DuplexRecapTurn(
    val turnId: Int,
    val userText: String?,
    val userSpeechDurationMs: Long,
    val aiText: String,
    val toolSummaries: List<String>,
    val interrupted: Boolean,
)

enum class DuplexCallMode { VIDEO, VOICE, SCREEN_SHARE }

data class DuplexCallPerfSummary(
    val durationMs: Long,
    val prefillTps: Double?,
    val decodeTps: Double?,
    val dsparkAcceptRate: Double?,
    val ttsRtf: Double?,
    val t2wRtf: Double?,
    val audioUnderruns: Int,
) {
    companion object {
        internal fun fromSnapshots(durationMs: Long, snapshots: List<Pair<String, Int>>): DuplexCallPerfSummary {
            val counters = snapshots.mapNotNull { (json, _) ->
                runCatching { org.json.JSONObject(json) }.getOrNull()
            }
            fun total(key: String): Double = counters.sumOf { it.optDouble(key, 0.0) }
            fun ratio(numerator: String, denominator: String, scale: Double = 1.0): Double? =
                (total(numerator) * scale / total(denominator)).takeIf { it.isFinite() && it >= 0.0 }
            return DuplexCallPerfSummary(
                durationMs.coerceAtLeast(0L),
                ratio("prefill_tokens", "prefill_ms", 1_000.0),
                ratio("decode_tokens", "decode_ms", 1_000.0),
                ratio("dspark_accepted", "dspark_drafted")?.coerceAtMost(1.0),
                ratio("tts_compute_ms", "tts_audio_ms"),
                ratio("t2w_compute_ms", "t2w_audio_ms"),
                snapshots.sumOf { it.second.coerceAtLeast(0) },
            )
        }
    }
}

/** Format strings take a duration in seconds or an integer count, respectively. */
data class DuplexRecapStrings(
    val spokenTurn: String = "Spoken turn (%.1fs)",
    val videoCall: String = "Video call",
    val voiceCall: String = "Voice call",
    val duration: String = "Duration: %.1fs",
    val turnCount: String = "Turns: %d",
    val interruptedCount: String = "Interrupted turns: %d",
    val notes: String = "Notes",
    val screenShare: String = "Screen share",
    val perfThroughput: String = "Prefill %1\$s · Decode %2\$s tok/s",
    val perfAudio: String = "DSpark %1\$s · TTS RTF %2\$s · T2W RTF %3\$s",
    val perfUnderruns: String = "Audio underruns: %d",
    val tools: String = "Tools",
    val locale: Locale = Locale.ROOT,
)

/** Stores committed turns in timeline order and returns immutable turn values for display. */
class DuplexCallRecapFormatter(
    turns: List<DuplexRecapTurn> = emptyList(),
    private val strings: DuplexRecapStrings = DuplexRecapStrings(),
) {
    private val timeline = LinkedHashMap<Int, DuplexRecapTurn>()

    init {
        turns.forEach { recordTurn(it) }
    }

    /** Repeated commits preserve the original position and any verbatim user text already present. */
    @Synchronized
    fun recordTurn(turn: DuplexRecapTurn): DuplexRecapTurn {
        val previous = timeline[turn.turnId]
        val merged = turn.copy(
            userText = previous?.userText ?: turn.userText?.takeUnless { it.isBlank() },
            userSpeechDurationMs = maxOf(0L, previous?.userSpeechDurationMs ?: 0L, turn.userSpeechDurationMs),
            aiText = turn.aiText.ifBlank { previous?.aiText.orEmpty() },
            toolSummaries = cleanEntries(previous?.toolSummaries.orEmpty() + turn.toolSummaries),
            interrupted = turn.interrupted || previous?.interrupted == true,
        )
        timeline[turn.turnId] = merged
        return merged
    }

    /** Returns the replacement for the existing bubble, or null if no placeholder can be patched. */
    @Synchronized
    fun patchTurnUserText(turnId: Int, transcript: String): DuplexRecapTurn? {
        val turn = timeline[turnId] ?: return null
        if (turn.userText != null || turn.userSpeechDurationMs <= 0L || transcript.isBlank()) return null
        return turn.copy(userText = transcript).also { timeline[turnId] = it }
    }

    @Synchronized
    fun timelineTurns(): List<DuplexRecapTurn> = java.util.Collections.unmodifiableList(ArrayList(timeline.values))

    /** Returns null when the turn has no user text or recorded speech. */
    fun formatUserText(turn: DuplexRecapTurn): String? {
        turn.userText?.takeUnless { it.isBlank() }?.let { return it }
        if (turn.userSpeechDurationMs <= 0L) return null
        return String.format(strings.locale, strings.spokenTurn, turn.userSpeechDurationMs / 1_000.0)
    }

    @Synchronized
    fun formatCallSummary(
        mode: DuplexCallMode,
        durationMs: Long,
        keyNotes: List<String> = emptyList(),
        perf: DuplexCallPerfSummary? = null,
    ): String = buildString {
        append(when (mode) {
            DuplexCallMode.VIDEO -> strings.videoCall
            DuplexCallMode.VOICE -> strings.voiceCall
            DuplexCallMode.SCREEN_SHARE -> strings.screenShare
        })
        append(" · ")
        append(String.format(strings.locale, strings.duration, (perf?.durationMs ?: durationMs).coerceAtLeast(0L) / 1_000.0))
        append(" · ")
        append(String.format(strings.locale, strings.turnCount, timeline.size))
        val interrupted = timeline.values.count { it.interrupted }
        if (interrupted > 0) {
            append(" · ").append(String.format(strings.locale, strings.interruptedCount, interrupted))
        }
        if (perf != null) {
            fun metric(value: Double?, format: String) =
                value?.let { String.format(strings.locale, format, it) } ?: "—"
            append('\n')
            append(String.format(strings.locale, strings.perfThroughput,
                metric(perf.prefillTps, "%.1f"), metric(perf.decodeTps, "%.1f")))
            append('\n')
            append(String.format(strings.locale, strings.perfAudio,
                metric(perf.dsparkAcceptRate?.times(100), "%.1f%%"),
                metric(perf.ttsRtf, "%.2f"), metric(perf.t2wRtf, "%.2f")))
            append(" · ")
            append(String.format(strings.locale, strings.perfUnderruns, perf.audioUnderruns))
        }
        appendSection(strings.notes, cleanEntries(keyNotes))
        appendSection(strings.tools, cleanEntries(timeline.values.flatMap { it.toolSummaries }))
    }

    private fun cleanEntries(entries: List<String>): List<String> =
        java.util.Collections.unmodifiableList(entries.map { it.trim() }.filter { it.isNotEmpty() }.distinct())

    private fun StringBuilder.appendSection(title: String, entries: List<String>) {
        if (entries.isEmpty()) return
        append('\n').append(title).append(": ").append(entries.joinToString(" · "))
    }
}

internal fun localizedDuplexCallRecap(context: Context): DuplexCallRecapFormatter =
    DuplexCallRecapFormatter(
        strings = DuplexRecapStrings(
            spokenTurn = context.getString(R.string.omni_recap_spoken),
            videoCall = context.getString(R.string.omni_wechat_video_call),
            voiceCall = context.getString(R.string.omni_wechat_voice_call),
            duration = context.getString(R.string.omni_recap_duration),
            turnCount = context.getString(R.string.omni_recap_turns),
            interruptedCount = context.getString(R.string.omni_recap_interrupted),
            notes = context.getString(R.string.omni_recap_notes),
            tools = context.getString(R.string.omni_recap_tools),
            screenShare = context.getString(R.string.omni_screen_share_start),
            perfThroughput = context.getString(R.string.omni_recap_throughput),
            perfAudio = context.getString(R.string.omni_recap_audio),
            perfUnderruns = context.getString(R.string.omni_recap_underruns),
            locale = context.resources.configuration.locales[0],
        ),
    )

internal fun DuplexCallRecapFormatter.buildSession(
    mode: DuplexCallMode,
    durationMs: Long,
    startedAtMs: Long,
): MeetingMinutesExporter.Session {
    val turns = timelineTurns().map {
        MeetingMinutesExporter.Turn(formatUserText(it).orEmpty(), it.aiText, it.toolSummaries)
    }
    return MeetingMinutesExporter.Session(
        MeetingMinutesExporter.CallMode.valueOf(mode.name),
        durationMs,
        startedAtMs,
        turns,
    )
}

internal fun DuplexCallRecapFormatter.publish(
    mode: DuplexCallMode,
    durationMs: Long,
    startedAtMs: Long,
    perf: DuplexCallPerfSummary,
    onRecap: (String, MeetingMinutesExporter.Session) -> Unit,
) {
    onRecap(
        formatCallSummary(mode, durationMs, perf = perf),
        buildSession(mode, durationMs, startedAtMs),
    )
}
