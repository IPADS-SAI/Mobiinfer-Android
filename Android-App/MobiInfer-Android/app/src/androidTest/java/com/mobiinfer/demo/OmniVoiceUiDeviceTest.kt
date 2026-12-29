package com.mobiinfer.demo

import android.Manifest
import android.app.ActivityManager
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.media.AudioAttributes
import android.media.AudioDeviceInfo
import android.media.AudioFormat
import android.media.AudioManager
import android.media.AudioTrack
import android.os.SystemClock
import android.util.Log
import android.view.View
import android.view.ViewGroup
import android.widget.RadioButton
import android.widget.TextView
import androidx.test.core.app.ActivityScenario
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.mobiinfer.demo.diagnostics.MessageDiagnosticsSnapshot
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Opt-in, acoustic UI acceptance for the isolated .o55verify application.
 *
 * Uses normal AudioTrack playback through the phone speaker as microphone stimulus. The fixture
 * must contain known speech, not silence or a tone. No microphone injection or app test hook is used.
 * The handset needs an enabled speaker and microphone, sufficient media volume, and a quiet room.
 */
@RunWith(AndroidJUnit4::class)
class OmniVoiceUiDeviceTest {
    @Test
    fun recordsTranscriptionAndPlaysVoiceReply() {
        val args = InstrumentationRegistry.getArguments()
        assumeTrue(args.getString("omniVoiceUiTest") == "true")
        val instrumentation = InstrumentationRegistry.getInstrumentation()
        val app = instrumentation.targetContext
        check(app.packageName.endsWith(".o55verify")) { "Use the isolated .o55verify application" }

        val modelId = args.getString("omniModelId") ?: "minicpm-o-5_5-q3k"
        val expectedText = requireNotNull(args.getString("omniExpectedText")).also { require(it.isNotBlank()) }
        val expectedReply = requireNotNull(args.getString("omniExpectedReply")).also { require(it.isNotBlank()) }
        val fixture = readFixture(File(requireNotNull(args.getString("omniSpeechPcm"))))
        val audio = checkNotNull(app.getSystemService(AudioManager::class.java))
        val speaker = checkNotNull(audio.getDevices(AudioManager.GET_DEVICES_OUTPUTS)
            .firstOrNull { it.type == AudioDeviceInfo.TYPE_BUILTIN_SPEAKER }) { "Built-in speaker unavailable" }
        assertTrue("Media volume is muted", audio.getStreamVolume(AudioManager.STREAM_MUSIC) > 0)
        assertTrue("Another audio stream is already playing", audio.activePlaybackConfigurations.isEmpty())

        if (app.checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            instrumentation.uiAutomation.grantRuntimePermission(app.packageName, Manifest.permission.RECORD_AUDIO)
        }
        assertEquals(PackageManager.PERMISSION_GRANTED, app.checkSelfPermission(Manifest.permission.RECORD_AUDIO))

        LlamaEngine.getInstance(app)
        runBlocking { withTimeout(60_000) { LlamaEngine.awaitBackendProbed() } }
        assertTrue("Hexagon backend unavailable", LlamaEngine.getActiveBackend().isHexagonNpu)
        val model = checkNotNull(ModelInfo.findModelFor(modelId, LlamaEngine.getActiveBackend()))
        assertTrue("Installed Omni bundle required", model.isOmni && ModelStorage.modelsExist(app, model))

        ActivityScenario.launch<OmniVoiceActivity>(Intent(app, OmniVoiceActivity::class.java)
            .putExtra(OmniVoiceActivity.EXTRA_MODEL_ID, modelId)).use { scenario ->
            scenario.awaitText(app.getString(R.string.omni_voice_ready))
            scenario.assertModeChecked(R.string.omni_voice_transcribe)
            recordFixture(scenario, app, audio, speaker, fixture)
            scenario.awaitText(expectedText, substring = true)
            scenario.awaitText(app.getString(R.string.omni_voice_ready))
            assertTrue("Transcription unexpectedly started playback", audio.activePlaybackConfigurations.isEmpty())
            Log.i(TAG, "Real-microphone transcription matched the known speech fixture")

            scenario.clickControl(R.string.omni_voice_reply)
            scenario.assertModeChecked(R.string.omni_voice_reply)
            recordFixture(scenario, app, audio, speaker, fixture)
            // The fixture's AudioTrack has stopped and been released. Detect the app's
            // independent playback before waiting for the reply text, so short replies count.
            assertTrue("No spoken reply playback became active within 240 seconds",
                scenario.awaitWhileMemoryAvailable(240_000) {
                    audio.activePlaybackConfigurations.any {
                        it.audioAttributes.usage == AudioAttributes.USAGE_MEDIA &&
                            it.audioAttributes.contentType == AudioAttributes.CONTENT_TYPE_SPEECH
                    }
                })
            scenario.awaitText(expectedReply, substring = true)
            assertTrue("Voice playback reported a failure",
                !scenario.visibleText(app.getString(R.string.omni_voice_playback_error), substring = false))
            Log.i(TAG, "Voice reply text matched and the app started media-speech playback after fixture release")
        }
    }

    private fun recordFixture(
        scenario: ActivityScenario<OmniVoiceActivity>,
        app: Context,
        audio: AudioManager,
        speaker: AudioDeviceInfo,
        samples: ShortArray,
    ) {
        scenario.clickControl(R.string.omni_voice_record)
        scenario.awaitText(app.getString(R.string.omni_voice_recording), timeoutMs = 3_000)
        SystemClock.sleep(350)
        try {
            playFixture(speaker, samples)
            assertTrue("Fixture playback still active after release",
                awaitCondition(2_000) { audio.activePlaybackConfigurations.isEmpty() })
        } finally {
            scenario.clickControl(R.string.omni_voice_stop_recording)
        }
    }

    private fun playFixture(speaker: AudioDeviceInfo, samples: ShortArray) {
        val rate = OmniEngine.INPUT_SAMPLE_RATE
        val format = AudioFormat.Builder().setSampleRate(rate)
            .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
            .setEncoding(AudioFormat.ENCODING_PCM_16BIT).build()
        val buffer = AudioTrack.getMinBufferSize(rate, AudioFormat.CHANNEL_OUT_MONO, AudioFormat.ENCODING_PCM_16BIT)
        require(buffer > 0)
        val track = AudioTrack.Builder()
            .setAudioAttributes(AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_MEDIA)
                .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH).build())
            .setAudioFormat(format)
            .setTransferMode(AudioTrack.MODE_STREAM)
            .setBufferSizeInBytes(buffer)
            .build()
        try {
            check(track.state == AudioTrack.STATE_INITIALIZED)
            assertTrue("Unable to request the built-in speaker", track.setPreferredDevice(speaker))
            track.play()
            val written = track.write(samples, 0, samples.size, AudioTrack.WRITE_BLOCKING)
            assertEquals("Incomplete speech fixture write", samples.size, written)
            assertEquals("Fixture is not routed to the built-in speaker", speaker.id, track.routedDevice?.id)
            assertTrue("Speech fixture playback did not drain",
                awaitCondition(3_000) { track.playbackHeadPosition >= written })
            SystemClock.sleep(250)
        } finally {
            track.release()
        }
    }

    private fun readFixture(file: File): ShortArray {
        val rate = OmniEngine.INPUT_SAMPLE_RATE
        val bytes = file.length()
        require(bytes in rate.toLong()..(rate * 16L) && bytes % 2L == 0L) {
            "Expected 0.5–8 seconds of raw 16 kHz mono PCM16"
        }
        val buffer = ByteBuffer.wrap(file.readBytes()).order(ByteOrder.LITTLE_ENDIAN).asShortBuffer()
        return ShortArray(buffer.remaining()).also { buffer.get(it) }
    }

    private fun ActivityScenario<OmniVoiceActivity>.awaitText(
        text: String,
        substring: Boolean = false,
        timeoutMs: Long = 240_000,
    ) {
        assertTrue("Timed out waiting for visible text: $text",
            awaitWhileMemoryAvailable(timeoutMs) { visibleText(text, substring) })
    }

    private fun ActivityScenario<OmniVoiceActivity>.awaitWhileMemoryAvailable(
        timeoutMs: Long,
        condition: () -> Boolean,
    ): Boolean {
        val app = InstrumentationRegistry.getInstrumentation().targetContext
        val manager = checkNotNull(app.getSystemService(ActivityManager::class.java))
        val memory = ActivityManager.MemoryInfo()
        var nextMemoryCheck = 0L
        return awaitCondition(timeoutMs) {
            val now = SystemClock.elapsedRealtime()
            if (now >= nextMemoryCheck) {
                nextMemoryCheck = now + 1_000
                manager.getMemoryInfo(memory)
                val availableMiB = MessageDiagnosticsSnapshot.readProcMemAvailableMb()
                    ?: (memory.availMem / (1024L * 1024L)).toInt()
                if (memory.lowMemory || availableMiB < WATCHDOG_HEADROOM_MIB) {
                    onActivity { activity -> activity.finish() }
                    error("Finished the Omni Activity under memory pressure ($availableMiB MiB available)")
                }
            }
            condition()
        }
    }

    private fun ActivityScenario<OmniVoiceActivity>.visibleText(text: String, substring: Boolean): Boolean {
        var found = false
        onActivity { activity ->
            found = visibleTextViews(activity.window.decorView).any {
                if (substring) it.text.contains(text) else it.text.toString() == text
            }
        }
        return found
    }

    private fun ActivityScenario<OmniVoiceActivity>.clickControl(label: Int) {
        onActivity { activity ->
            val text = activity.getString(label)
            val control = visibleTextViews(activity.window.decorView)
                .singleOrNull { it.isEnabled && it.isClickable && it.text.toString() == text }
            checkNotNull(control) { "No unique enabled control labeled $text" }.performClick()
        }
    }

    private fun ActivityScenario<OmniVoiceActivity>.assertModeChecked(label: Int) {
        onActivity { activity ->
            val text = activity.getString(label)
            val mode = visibleTextViews(activity.window.decorView).filterIsInstance<RadioButton>()
                .singleOrNull { it.text.toString() == text }
            assertTrue("Expected $text to be selected", mode?.isChecked == true)
        }
    }

    private fun visibleTextViews(view: View): Sequence<TextView> = sequence {
        if (!view.isShown) return@sequence
        if (view is TextView) yield(view)
        if (view is ViewGroup) {
            for (index in 0 until view.childCount) yieldAll(visibleTextViews(view.getChildAt(index)))
        }
    }

    private fun awaitCondition(timeoutMs: Long, check: () -> Boolean): Boolean {
        val deadline = SystemClock.elapsedRealtime() + timeoutMs
        while (SystemClock.elapsedRealtime() < deadline) {
            if (check()) return true
            SystemClock.sleep(100)
        }
        return false
    }

    companion object {
        private const val TAG = "OmniVoiceUiDeviceTest"
        private const val WATCHDOG_HEADROOM_MIB = 2100
    }
}
