package com.mobiinfer.demo

import android.content.Context
import android.os.Bundle
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeoutOrNull
import java.util.Locale
import java.util.UUID

internal class SystemTtsSpeaker(private val context: Context) : ChatReadAloudSpeaker {
    private val focus = ChatSpeechAudioFocus(context)
    private val initialization = Mutex()
    private var engine: TextToSpeech? = null
    private var initStatus: CompletableDeferred<Int>? = null
    private var currentPlayback: Any? = null
    private var released = false

    private suspend fun getEngine(): TextToSpeech? = initialization.withLock {
        if (released) return@withLock null
        if (engine == null) {
            val status = CompletableDeferred<Int>()
            withContext(NonCancellable) {
                val created = withContext(Dispatchers.IO) {
                    TextToSpeech(context.applicationContext) { status.complete(it) }
                }
                if (released) created.shutdown() else {
                    engine = created
                    initStatus = status
                }
            }
        }
        currentCoroutineContext().ensureActive()
        if (withTimeoutOrNull(10_000L) { initStatus?.await() } == TextToSpeech.SUCCESS) {
            return@withLock engine
        }
        engine?.shutdown()
        engine = null
        initStatus = null
        null
    }

    override suspend fun speak(
        sentences: List<String>,
        speechRate: Float,
        onStarted: () -> Unit,
        onFinished: () -> Unit,
        onError: (String) -> Unit,
    ) {
        val unavailable = context.getString(R.string.read_aloud_system_error)
        focus.play({ onError(context.getString(R.string.read_aloud_playback_error)) }) {
            val tts = getEngine()
            if (tts == null) {
                onError(unavailable)
                return@play
            }
            val playback = Any()
            currentPlayback = playback
            try {
                tts.setAudioAttributes(ChatSpeechAudioFocus.attributes)
                tts.setSpeechRate(speechRate)
                for ((index, sentence) in sentences.withIndex()) {
                    val locale = readAloudSpeechLocale(sentence, context.resources.configuration.locales[0])
                    if (tts.setLanguage(locale) < TextToSpeech.LANG_AVAILABLE) {
                        tts.setLanguage(context.resources.configuration.locales[0])
                    }
                    val queue = if (index == 0) TextToSpeech.QUEUE_FLUSH else TextToSpeech.QUEUE_ADD
                    if (!speakSentence(tts, sentence, queue, if (index == 0) onStarted else ({ }))) {
                        onError(unavailable)
                        return@play
                    }
                }
                onFinished()
            } finally {
                if (currentPlayback === playback) {
                    currentPlayback = null
                    tts.stop()
                }
            }
        }
    }

    private suspend fun speakSentence(
        tts: TextToSpeech,
        sentence: String,
        queue: Int,
        onStarted: () -> Unit,
    ): Boolean {
        val id = UUID.randomUUID().toString()
        val events = Channel<Event>(2)
        tts.setOnUtteranceProgressListener(object : UtteranceProgressListener() {
            override fun onStart(utteranceId: String) = send(utteranceId, Event.START)
            override fun onDone(utteranceId: String) = send(utteranceId, Event.DONE)
            @Deprecated("Required by UtteranceProgressListener")
            override fun onError(utteranceId: String) = send(utteranceId, Event.ERROR)
            override fun onError(utteranceId: String, errorCode: Int) = send(utteranceId, Event.ERROR)
            override fun onStop(utteranceId: String, interrupted: Boolean) = send(utteranceId, Event.ERROR)

            private fun send(utteranceId: String, event: Event) {
                if (utteranceId == id) events.trySend(event)
            }
        })
        try {
            if (tts.speak(sentence, queue, Bundle(), id) != TextToSpeech.SUCCESS) return false
            return withTimeoutOrNull(90_000L) {
                var event = events.receive()
                if (event == Event.START) {
                    onStarted()
                    event = events.receive()
                }
                event == Event.DONE
            } ?: false
        } finally {
            events.cancel()
        }
    }

    override fun stop() {
        focus.stop()
        if (currentPlayback != null) {
            currentPlayback = null
            engine?.stop()
        }
    }

    override fun release() {
        released = true
        stop()
        engine?.shutdown()
        engine = null
        initStatus = null
    }

    private enum class Event { START, DONE, ERROR }
}

internal fun readAloudSpeechLocale(sentence: String, preferred: Locale): Locale = when {
    kana.containsMatchIn(sentence) -> if (preferred.language == "ja") preferred else Locale.JAPANESE
    hangul.containsMatchIn(sentence) -> if (preferred.language == "ko") preferred else Locale.KOREAN
    han.containsMatchIn(sentence) -> if (preferred.language == "zh") preferred else Locale.SIMPLIFIED_CHINESE
    german.containsMatchIn(sentence) -> Locale.GERMAN
    english.containsMatchIn(sentence) -> Locale.ENGLISH
    preferred.language in setOf("en", "de") -> preferred
    else -> Locale.ENGLISH
}

private val han = Regex("""\p{sc=Han}""")
private val kana = Regex("""[\p{sc=Hiragana}\p{sc=Katakana}]""")
private val hangul = Regex("""\p{sc=Hangul}""")
private val german = Regex("""(?i)[äöüß]|\b(der|die|das|und|nicht|ist|ein|eine|sind|ich|wir)\b""")
private val english = Regex("""(?i)\b(the|and|this|that|with|are|you|they|we)\b""")
