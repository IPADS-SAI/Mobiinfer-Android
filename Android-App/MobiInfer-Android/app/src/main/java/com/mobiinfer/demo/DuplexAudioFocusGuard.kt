package com.mobiinfer.demo

import android.content.Context
import android.media.AudioAttributes
import android.media.AudioFocusRequest
import android.media.AudioManager
import android.os.Build
import android.os.Handler
import android.os.Looper
import androidx.annotation.RequiresApi

/**
 * Owns audio focus for one duplex call. Request focus before starting capture or playback,
 * and release it when the call ends. Focus callbacks run on the main thread and should return
 * promptly. The caller owns pausing, resuming, and closing its audio devices.
 */
class DuplexAudioFocusGuard(
    context: Context,
    onPermanentLoss: () -> Unit,
    onTransientPause: () -> Unit,
    onDuck: (ducked: Boolean) -> Unit,
    onFocusRegained: () -> Unit,
    private val audioUsage: Int = AudioAttributes.USAGE_VOICE_COMMUNICATION,
) {
    private val state = DuplexAudioFocusState(
        onPermanentLoss, onTransientPause, onDuck, onFocusRegained,
    )
    private val audioManager = context.getSystemService(AudioManager::class.java)
    private val listener = AudioManager.OnAudioFocusChangeListener { change ->
        when (change) {
            AudioManager.AUDIOFOCUS_LOSS -> state.onFocusChange(DuplexAudioFocusState.Change.LOSS)
            AudioManager.AUDIOFOCUS_LOSS_TRANSIENT -> state.onFocusChange(DuplexAudioFocusState.Change.PAUSE)
            AudioManager.AUDIOFOCUS_LOSS_TRANSIENT_CAN_DUCK -> state.onFocusChange(DuplexAudioFocusState.Change.DUCK)
            AudioManager.AUDIOFOCUS_GAIN -> state.onFocusChange(DuplexAudioFocusState.Change.GAIN)
        }
    }
    private val modernFocus = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
        audioManager?.let { runCatching { Api26Focus(it, listener, audioUsage) }.getOrNull() }
    } else {
        null
    }

    /** Returns true when focus is held. A rejected request can be retried. */
    @Suppress("DEPRECATION")
    fun request(): Boolean = state.request {
        runCatching {
            val result = modernFocus?.request() ?: audioManager?.requestAudioFocus(
                listener,
                legacyStreamTypeForUsage(audioUsage),
                AudioManager.AUDIOFOCUS_GAIN_TRANSIENT_EXCLUSIVE,
            )
            result == AudioManager.AUDIOFOCUS_REQUEST_GRANTED
        }.getOrDefault(false)
    }

    @Suppress("DEPRECATION")
    fun release() {
        state.release {
            runCatching {
                if (modernFocus != null) {
                    modernFocus.abandon()
                } else {
                    audioManager?.abandonAudioFocus(listener)
                }
            }
        }
    }

    @RequiresApi(Build.VERSION_CODES.O)
    private class Api26Focus(
        private val audioManager: AudioManager,
        listener: AudioManager.OnAudioFocusChangeListener,
        audioUsage: Int,
    ) {
        private val request = AudioFocusRequest.Builder(AudioManager.AUDIOFOCUS_GAIN_TRANSIENT_EXCLUSIVE)
            .setAudioAttributes(
                AudioAttributes.Builder()
                    .setUsage(audioUsage)
                    .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                    .build(),
            )
            .setWillPauseWhenDucked(true)
            .setOnAudioFocusChangeListener(listener, Handler(Looper.getMainLooper()))
            .build()

        fun request(): Int = audioManager.requestAudioFocus(request)

        fun abandon() = audioManager.abandonAudioFocusRequest(request)
    }

    internal companion object {
        fun legacyStreamTypeForUsage(audioUsage: Int): Int =
            if (audioUsage == AudioAttributes.USAGE_MEDIA) {
                AudioManager.STREAM_MUSIC
            } else {
                AudioManager.STREAM_VOICE_CALL
            }
    }
}

internal class DuplexAudioFocusState(
    private val onPermanentLoss: () -> Unit,
    private val onTransientPause: () -> Unit,
    private val onDuck: (Boolean) -> Unit,
    private val onFocusRegained: () -> Unit,
) {
    enum class Change { LOSS, PAUSE, DUCK, GAIN }

    private enum class Status { IDLE, ACTIVE, LOST, RELEASED }

    private var status = Status.IDLE
    private var paused = false
    private var ducked = false

    @Synchronized
    fun request(acquire: () -> Boolean): Boolean = when (status) {
        Status.IDLE -> acquire().also { if (it) status = Status.ACTIVE }
        Status.ACTIVE -> !paused
        Status.LOST, Status.RELEASED -> false
    }

    @Synchronized
    fun onFocusChange(change: Change) {
        if (status != Status.ACTIVE) return
        when (change) {
            Change.LOSS -> {
                status = Status.LOST
                onPermanentLoss()
            }
            Change.PAUSE -> if (!paused) {
                paused = true
                onTransientPause()
            }
            Change.DUCK -> if (!ducked) {
                ducked = true
                onDuck(true)
            }
            Change.GAIN -> {
                val wasInterrupted = paused || ducked
                paused = false
                if (ducked) {
                    ducked = false
                    onDuck(false)
                }
                if (wasInterrupted && status == Status.ACTIVE) onFocusRegained()
            }
        }
    }

    @Synchronized
    fun release(abandon: () -> Unit) {
        if (status == Status.RELEASED) return
        status = Status.RELEASED
        abandon()
    }
}
