package com.mobiinfer.demo

import android.content.Context
import android.media.AudioAttributes
import android.media.AudioFocusRequest
import android.media.AudioManager
import android.os.Build
import android.os.Handler
import android.os.Looper
import androidx.annotation.RequiresApi
import kotlinx.coroutines.Job
import kotlinx.coroutines.coroutineScope

internal class ChatSpeechAudioFocus internal constructor(
    private val acquireFocus: (onFocusLoss: () -> Unit) -> (() -> Unit)?,
) {
    constructor(context: Context) : this(
        systemFocusAcquirer(context.getSystemService(AudioManager::class.java)),
    )

    @Volatile
    private var playback: Job? = null

    suspend fun play(onDenied: () -> Unit, block: suspend () -> Unit) = coroutineScope {
        val job = coroutineContext[Job]
        playback = job
        val abandon = acquireFocus { job?.cancel() }
        try {
            if (abandon != null) block() else onDenied()
        } finally {
            runCatchingNonCancellation { abandon?.invoke() }
            if (playback === job) playback = null
        }
    }

    fun stop() {
        playback?.cancel()
    }

    @RequiresApi(Build.VERSION_CODES.O)
    private class Api26Focus(
        private val audioManager: AudioManager,
        listener: AudioManager.OnAudioFocusChangeListener,
    ) {
        private val request = AudioFocusRequest.Builder(AudioManager.AUDIOFOCUS_GAIN_TRANSIENT_MAY_DUCK)
            .setAudioAttributes(attributes)
            .setWillPauseWhenDucked(true)
            .setOnAudioFocusChangeListener(listener, Handler(Looper.getMainLooper()))
            .build()

        fun request(): Int = audioManager.requestAudioFocus(request)

        fun abandon() {
            audioManager.abandonAudioFocusRequest(request)
        }
    }

    companion object {
        val attributes: AudioAttributes by lazy {
            AudioAttributes.Builder()
                .setUsage(AudioAttributes.USAGE_MEDIA)
                .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                .build()
        }

        @Suppress("DEPRECATION")
        private fun systemFocusAcquirer(
            audioManager: AudioManager?,
        ): (onFocusLoss: () -> Unit) -> (() -> Unit)? = { onFocusLoss ->
            if (audioManager == null) {
                null
            } else {
                val listener = AudioManager.OnAudioFocusChangeListener { change ->
                    if (change < 0) onFocusLoss()
                }
                runCatching<(() -> Unit)?> {
                    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                        val modern = Api26Focus(audioManager, listener)
                        if (modern.request() == AudioManager.AUDIOFOCUS_REQUEST_GRANTED) {
                            { modern.abandon() }
                        } else {
                            null
                        }
                    } else {
                        val result = audioManager.requestAudioFocus(
                            listener,
                            AudioManager.STREAM_MUSIC,
                            AudioManager.AUDIOFOCUS_GAIN_TRANSIENT_MAY_DUCK,
                        )
                        if (result == AudioManager.AUDIOFOCUS_REQUEST_GRANTED) {
                            {
                                audioManager.abandonAudioFocus(listener)
                                Unit
                            }
                        } else {
                            null
                        }
                    }
                }.getOrNull()
            }
        }
    }
}
