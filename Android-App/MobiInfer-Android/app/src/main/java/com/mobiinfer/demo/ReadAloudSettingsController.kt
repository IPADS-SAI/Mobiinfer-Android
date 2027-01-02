package com.mobiinfer.demo

import android.view.View
import android.widget.TextView
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.core.view.ViewCompat
import androidx.core.view.isVisible
import androidx.lifecycle.lifecycleScope
import com.google.android.material.button.MaterialButton
import com.google.android.material.materialswitch.MaterialSwitch
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.text.NumberFormat

internal class ReadAloudSettingsController(private val activity: AppCompatActivity) {
    private val prefs = ModelPrefsStore.prefs(activity)
    private val engine = activity.findViewById<MaterialButton>(R.id.read_aloud_engine)
    private val detail = activity.findViewById<TextView>(R.id.read_aloud_engine_detail)
    private val autoSpeak = activity.findViewById<MaterialSwitch>(R.id.read_aloud_auto_speak)
    private val rate = activity.findViewById<MaterialButton>(R.id.read_aloud_rate)
    private val missingHint = activity.findViewById<View>(R.id.read_aloud_missing_hint)
    private val rates = listOf(0.8f, 1.0f, 1.25f, 1.5f)
    private var availabilityCheck: Job? = null

    init {
        ViewCompat.setAccessibilityHeading(activity.findViewById(R.id.read_aloud_title), true)
        renderEngine()
        renderRate()
        autoSpeak.isChecked = ModelPrefsStore.getReadAloudAutoSpeak(prefs)
        autoSpeak.setOnCheckedChangeListener { _, checked -> ModelPrefsStore.setReadAloudAutoSpeak(prefs, checked) }
        engine.setOnClickListener { showEngineSelector() }
        rate.setOnClickListener { showRateSelector() }
    }

    fun refreshAvailability() {
        availabilityCheck?.cancel()
        availabilityCheck = activity.lifecycleScope.launch {
            val available = withContext(Dispatchers.IO) {
                VoxCpmStreamingSpeaker.installedModel(activity.applicationContext) != null
            }
            missingHint.isVisible = !available
        }
    }

    private fun engineLabel(choice: ChatReadAloudEngine): Int = when (choice) {
        ChatReadAloudEngine.SYSTEM -> R.string.read_aloud_system
        ChatReadAloudEngine.VOXCPM -> R.string.read_aloud_voxcpm
    }

    private fun renderEngine() {
        val selected = ModelPrefsStore.getReadAloudEngine(prefs)
        engine.setText(engineLabel(selected))
        engine.contentDescription = activity.getString(R.string.read_aloud_engine_value, engine.text)
        detail.setText(when (selected) {
            ChatReadAloudEngine.SYSTEM -> R.string.read_aloud_system_detail
            ChatReadAloudEngine.VOXCPM -> R.string.read_aloud_voxcpm_detail
        })
    }

    private fun showEngineSelector() {
        val options = ChatReadAloudEngine.entries
        AlertDialog.Builder(activity)
            .setTitle(R.string.read_aloud_engine_title)
            .setSingleChoiceItems(
                options.map { activity.getText(engineLabel(it)) }.toTypedArray(),
                options.indexOf(ModelPrefsStore.getReadAloudEngine(prefs)),
            ) { dialog, index ->
                ModelPrefsStore.setReadAloudEngine(prefs, options[index])
                renderEngine()
                dialog.dismiss()
            }
            .show()
    }

    private fun formattedRate(value: Float): String {
        val format = NumberFormat.getNumberInstance(activity.resources.configuration.locales[0]).apply {
            minimumFractionDigits = 1
            maximumFractionDigits = 2
        }
        return format.format(value.toDouble())
    }

    private fun renderRate() {
        rate.text = activity.getString(R.string.read_aloud_rate_value, formattedRate(ModelPrefsStore.getReadAloudSpeechRate(prefs)))
    }

    private fun showRateSelector() {
        AlertDialog.Builder(activity)
            .setTitle(R.string.read_aloud_rate_title)
            .setSingleChoiceItems(
                rates.map { activity.getString(R.string.read_aloud_rate_option, formattedRate(it)) }.toTypedArray(),
                rates.indexOf(ModelPrefsStore.getReadAloudSpeechRate(prefs)),
            ) { dialog, index ->
                ModelPrefsStore.setReadAloudSpeechRate(prefs, rates[index])
                renderRate()
                dialog.dismiss()
            }
            .show()
    }
}
