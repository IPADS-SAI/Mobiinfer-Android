package com.mobiinfer.demo

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

enum class ChatReadAloudEngine(val wireValue: String) {
    SYSTEM("system"),
    VOXCPM("voxcpm"),
}

internal interface ChatReadAloudSpeaker {
    /** Suspends until playback ends or is cancelled. Callbacks run on the caller's dispatcher. */
    suspend fun speak(
        sentences: List<String>,
        speechRate: Float,
        onStarted: () -> Unit,
        onFinished: () -> Unit,
        onError: (String) -> Unit,
    )

    fun stop()
    fun release()
}

internal enum class VoxCpmFallback { NOT_INSTALLED, BUSY, UNAVAILABLE }
internal class VoxCpmUnavailable(val reason: VoxCpmFallback) : IllegalStateException()

/** Owned by the chat screen. All entry points are called on its UI scope. */
internal class ChatReadAloudController(
    private val scope: CoroutineScope,
    private val system: ChatReadAloudSpeaker,
    private val neural: ChatReadAloudSpeaker,
    private val engine: () -> ChatReadAloudEngine,
    private val autoEnabled: () -> Boolean,
    private val rate: () -> Float,
    private val codeCue: String,
    private val tableCue: String,
    private val onFallback: (VoxCpmFallback) -> Unit,
    private val onError: (String) -> Unit,
    private val playbackError: String,
) {
    private val activeId = MutableStateFlow<Long?>(null)
    val speakingMessageId = activeId.asStateFlow()

    private val preparing = MutableStateFlow(false)
    val isPreparing = preparing.asStateFlow()

    private var playback: Job? = null

    fun toggleSpeak(messageId: Long, rawText: String) {
        if (activeId.value == messageId) stop() else speak(messageId, rawText)
    }

    fun speakIfAutoEnabled(messageId: Long, rawText: String) {
        if (autoEnabled() && activeId.value != messageId) speak(messageId, rawText)
    }

    private fun speak(messageId: Long, rawText: String) {
        stop()
        val job = scope.launch(start = CoroutineStart.LAZY) {
            val self = coroutineContext[Job]
            try {
                val sentences = withContext(Dispatchers.Default) {
                    val answer = MarkdownEscape.normalizeResponseText(AssistantReply.parse(rawText).answer)
                    SpeechTextSanitizer.sentences(SpeechTextSanitizer.sanitize(answer, codeCue, tableCue))
                }
                if (sentences.isEmpty()) return@launch
                val speechRate = rate()
                val started = { if (playback === self) preparing.value = false }
                val error: (String) -> Unit = { if (playback === self) onError(it) }
                if (engine() == ChatReadAloudEngine.VOXCPM) {
                    try {
                        neural.speak(sentences, speechRate, started, {}, error)
                        return@launch
                    } catch (e: VoxCpmUnavailable) {
                        onFallback(e.reason)
                    }
                }
                system.speak(sentences, speechRate, started, {}, error)
            } catch (e: CancellationException) {
                throw e
            } catch (_: Exception) {
                if (playback === self) onError(playbackError)
            } finally {
                if (playback === self) {
                    playback = null
                    activeId.value = null
                    preparing.value = false
                }
            }
        }
        playback = job
        activeId.value = messageId
        preparing.value = true
        job.start()
    }

    fun stop() {
        val current = playback
        playback = null
        current?.cancel()
        system.stop()
        neural.stop()
        activeId.value = null
        preparing.value = false
    }

    fun release() {
        stop()
        system.release()
        neural.release()
    }
}
