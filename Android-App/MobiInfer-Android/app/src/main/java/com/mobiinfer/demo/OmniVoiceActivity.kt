package com.mobiinfer.demo

import android.Manifest
import android.annotation.SuppressLint
import android.content.pm.PackageManager
import android.os.Bundle
import android.util.Log
import android.view.MotionEvent
import android.view.View
import android.view.WindowManager
import android.widget.Button
import android.widget.RadioButton
import android.widget.TextView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.core.view.ViewCompat
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.lifecycle.lifecycleScope
import com.mobiinfer.demo.databinding.ActivityOmniVoiceBinding
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch

/** Local, turn-based microphone interaction for an installed MiniCPM-o bundle. */
internal class OmniVoiceActivity : AppCompatActivity() {
    private lateinit var status: TextView
    private lateinit var output: TextView
    private lateinit var recordButton: Button
    private lateinit var replyMode: RadioButton
    private var session: Job? = null
    private var activeSession: OmniVoiceSession? = null
    private var currentTurn: OmniVoiceSession.Turn? = null
    private var ready = false

    private val requestMicrophone = registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        status.setText(if (granted) R.string.omni_voice_ready else R.string.omni_voice_permission)
    }

    @SuppressLint("ClickableViewAccessibility")
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        title = getString(R.string.omni_voice_title)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        WindowCompat.setDecorFitsSystemWindows(window, false)
        val binding = ActivityOmniVoiceBinding.inflate(layoutInflater)
        setContentView(binding.root)
        ViewCompat.setOnApplyWindowInsetsListener(findViewById(android.R.id.content)) { view, insets ->
            val bars = insets.getInsets(
                WindowInsetsCompat.Type.systemBars() or WindowInsetsCompat.Type.displayCutout()
            )
            view.setPadding(bars.left, bars.top, bars.right, bars.bottom)
            insets
        }
        status = binding.tvOmniStatus
        output = binding.tvOmniOutput
        replyMode = binding.radioOmniReply
        binding.btnOmniBack.setOnClickListener { finish() }
        recordButton = binding.btnOmniRecord
        recordButton.setOnClickListener {
            val turn = currentTurn
            if (turn == null) beginRecording() else turn.held.set(false)
        }
        recordButton.setOnTouchListener { view, event ->
            when (event.actionMasked) {
                MotionEvent.ACTION_DOWN -> {
                    view.isPressed = true
                    view.performClick()
                    true
                }
                MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                    view.isPressed = false
                    currentTurn?.let {
                        if (event.actionMasked == MotionEvent.ACTION_CANCEL) it.discarded.set(true)
                        it.held.set(false)
                    }
                    true
                }
                else -> true
            }
        }
    }

    override fun onStart() {
        super.onStart()
        val previous = session
        val current = OmniVoiceSession()
        activeSession = current
        status.setText(R.string.omni_voice_loading)
        session = lifecycleScope.launch {
            previous?.join()
            try {
                val model = ModelInfo.findModelFor(
                    intent.getStringExtra(EXTRA_MODEL_ID), LlamaEngine.getActiveBackend(),
                )?.takeIf { it.isOmni } ?: error("Unknown or unsupported Omni model")
                current.run(
                    context = applicationContext,
                    model = model,
                    transcribeReplies = false,
                    onReady = ::showReady,
                    onProcessing = {
                        recordButton.isEnabled = false
                        status.setText(R.string.omni_voice_processing)
                        output.text = ""
                    },
                    onShort = { output.setText(R.string.omni_voice_short) },
                    onPlaybackError = { output.setText(R.string.omni_voice_playback_error) },
                    onResult = { text, _ -> output.text = text },
                )
            } catch (error: CancellationException) {
                throw error
            } catch (error: Exception) {
                Log.e(TAG, "Omni session failed", error)
                status.setText(R.string.omni_voice_error)
            } finally {
                if (activeSession === current) {
                    ready = false
                    recordButton.isEnabled = false
                    currentTurn = null
                }
            }
        }
    }

    override fun onPause() {
        currentTurn?.discarded?.set(true)
        currentTurn?.held?.set(false)
        super.onPause()
    }

    override fun onStop() {
        ready = false
        recordButton.isEnabled = false
        currentTurn = null
        val stopping = activeSession
        activeSession = null
        session?.cancel()
        stopping?.stop()
        super.onStop()
    }

    private fun beginRecording() {
        if (!ready || currentTurn != null) return
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            requestMicrophone.launch(Manifest.permission.RECORD_AUDIO)
            return
        }
        val turn = OmniVoiceSession.Turn(replyMode.isChecked)
        if (activeSession?.enqueue(turn) != true) return
        currentTurn = turn
        recordButton.setText(R.string.omni_voice_stop_recording)
        status.setText(R.string.omni_voice_recording)
    }

    private fun showReady() {
        currentTurn = null
        ready = true
        recordButton.setText(R.string.omni_voice_record)
        recordButton.isEnabled = true
        status.setText(R.string.omni_voice_ready)
    }

    companion object {
        const val EXTRA_MODEL_ID = "omni_model_id"
        private const val TAG = "OmniVoiceActivity"
    }
}
