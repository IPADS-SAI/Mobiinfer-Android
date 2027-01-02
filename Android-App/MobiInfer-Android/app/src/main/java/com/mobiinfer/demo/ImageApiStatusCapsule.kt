package com.mobiinfer.demo

import android.content.ClipData
import android.content.ClipDescription
import android.content.ClipboardManager
import android.content.Intent
import android.content.res.ColorStateList
import android.os.Build
import android.os.PersistableBundle
import android.util.Log
import android.view.View
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.core.view.ViewCompat
import androidx.lifecycle.lifecycleScope
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/**
 * Compact status capsule displayed below the top bar in [MainActivity] ONLY
 * while the standalone Image Generation Local API server is running.
 * Completely independent of the LLM [LocalApiStatusCapsule].
 */
internal class ImageApiStatusCapsule(
    private val activity: AppCompatActivity,
    private val container: View,
    private val triggerView: View,
    private val dotView: View,
    private val workingProgress: View,
    private val labelView: TextView,
    private val copyButton: View,
    private val stopButton: View,
) {
    private var currentInfo: ImageLocalApiController.RunningInfo = ImageLocalApiController.RunningInfo()
    private var activeDialog: AlertDialog? = null
    private var stopping = false

    init {
        triggerView.setOnClickListener {
            if (currentInfo.running) {
                val intent = Intent(activity, ModelManagerActivity::class.java).apply {
                    putExtra(ModelManagerActivity.EXTRA_OPEN_IMAGE_TAB, true)
                }
                activity.startActivity(intent)
            }
        }
        copyButton.setOnClickListener { onCopyCurlClicked() }
        stopButton.setOnClickListener { stopImageApiAsync() }
    }

    private fun stopImageApiAsync() {
        if (stopping) return
        stopping = true
        stopButton.isEnabled = false
        copyButton.isEnabled = false
        val appCtx = activity.applicationContext
        activity.lifecycleScope.launch {
            try {
                withContext(Dispatchers.IO) {
                    ImageLocalApiController.stop(appCtx, releaseEngine = true)
                }
                if (!activity.isDestroyed && !activity.isFinishing) {
                    Toast.makeText(activity, R.string.image_api_stopped_toast, Toast.LENGTH_SHORT).show()
                }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                Log.w(TAG, "Failed to stop Image API from status capsule", e)
            } finally {
                stopping = false
                if (!activity.isDestroyed && !activity.isFinishing) {
                    render(ImageLocalApiController.runningInfoFlow.value)
                }
            }
        }
    }

    fun render(info: ImageLocalApiController.RunningInfo) {
        currentInfo = info
        if (!info.running || info.port <= 0) {
            dismissDialogs()
            workingProgress.visibility = View.GONE
            dotView.visibility = View.VISIBLE
            ViewCompat.setBackgroundTintList(container, null)
            container.visibility = View.GONE
            stopping = false
            stopButton.isEnabled = true
            copyButton.isEnabled = true
            return
        }
        container.visibility = View.VISIBLE
        stopButton.isEnabled = !stopping
        copyButton.isEnabled = !stopping
        val compactEndpoint = LocalApiStatusCapsule.formatCompactEndpoint(
            displayUrl = info.displayUrl,
            bindHost = info.bindHost,
            port = info.port,
        )
        labelView.text = when {
            info.busy -> activity.getString(R.string.image_api_capsule_generating, compactEndpoint)
            info.totalRequests > 0L -> activity.getString(
                R.string.image_api_capsule_idle_count,
                compactEndpoint,
                info.totalRequests,
            )
            else -> activity.getString(R.string.image_api_capsule_idle, compactEndpoint)
        }
        val dotColorRes = when {
            info.busy -> R.color.monitor_dot_serving
            info.lastStatusCode >= 400 -> R.color.monitor_dot_error
            else -> R.color.monitor_dot_idle
        }
        ViewCompat.setBackgroundTintList(
            dotView,
            ColorStateList.valueOf(ContextCompat.getColor(activity, dotColorRes)),
        )
        if (info.busy) {
            dotView.visibility = View.GONE
            workingProgress.visibility = View.VISIBLE
            ViewCompat.setBackgroundTintList(
                container,
                ColorStateList.valueOf(ContextCompat.getColor(activity, R.color.primary_container)),
            )
        } else {
            workingProgress.visibility = View.GONE
            dotView.visibility = View.VISIBLE
            ViewCompat.setBackgroundTintList(container, null)
        }
    }

    fun dismissDialogs() {
        activeDialog?.dismiss()
        activeDialog = null
    }

    private fun onCopyCurlClicked() {
        if (activity.isDestroyed || activity.isFinishing || !currentInfo.running) return
        val baseUrl = currentInfo.displayUrl.ifBlank {
            LocalNetworkAddress.formatLoopbackEndpoint(currentInfo.port)
        }
        if (ImageLocalApiController.hasActiveApiKey()) {
            activeDialog?.dismiss()
            val dialog = AlertDialog.Builder(activity)
                .setTitle(R.string.local_api_copy_key_confirm_title)
                .setMessage(R.string.local_api_copy_key_confirm_message)
                .setPositiveButton(R.string.local_api_copy_with_placeholder) { _, _ ->
                    copyCurl(baseUrl, includeRealApiKey = false)
                }
                .setNeutralButton(R.string.local_api_copy_with_real_key) { _, _ ->
                    copyCurl(baseUrl, includeRealApiKey = true)
                }
                .setNegativeButton(R.string.cancel, null)
                .create()
            dialog.setOnDismissListener { if (activeDialog === dialog) activeDialog = null }
            activeDialog = dialog
            dialog.show()
        } else {
            copyCurl(baseUrl, includeRealApiKey = false)
        }
    }

    private fun copyCurl(baseUrl: String, includeRealApiKey: Boolean) {
        val epoch = currentInfo.epoch
        activity.lifecycleScope.launch {
            val context = activity.applicationContext
            val installed = withContext(Dispatchers.IO) { ImageLocalApiController.installedMediaModels(context) }
            if (currentInfo.running && currentInfo.epoch == epoch) {
                copyCurl(baseUrl, includeRealApiKey, installed)
            }
        }
    }

    private fun copyCurl(baseUrl: String, includeRealApiKey: Boolean, installed: List<ModelInfo>) {
        val stills = installed.filterNot { it.isH3Video }
        val modelId = stills.firstOrNull { it.id == currentInfo.loadedModelId }?.id
            ?: ImageLocalApiController.resolveDefaultImageModelFrom(activity.applicationContext, stills)?.id
        val authEnabled = ImageLocalApiController.hasActiveApiKey()
        val apiKey = if (includeRealApiKey && authEnabled) ImageLocalApiController.activeApiKey() else null
        val snippet = ImageApiSnippetBuilder.buildCurlCommand(
            ImageApiSnippetBuilder.Spec(
                baseUrl = baseUrl,
                modelId = modelId,
                authEnabled = authEnabled,
                apiKey = apiKey,
                includeRealApiKey = includeRealApiKey,
                videoModelId = installed.firstOrNull { it.isH3Video }?.id,
                includeImage = stills.isNotEmpty(),
            )
        )
        val clipboard = activity.getSystemService(ClipboardManager::class.java)
        val copied = try {
            if (clipboard != null) {
                val clip = ClipData.newPlainText("Image API curl", snippet)
                if (includeRealApiKey && authEnabled && Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                    clip.description.extras = PersistableBundle().apply {
                        putBoolean(ClipDescription.EXTRA_IS_SENSITIVE, true)
                    }
                }
                clipboard.setPrimaryClip(clip)
                true
            } else {
                false
            }
        } catch (e: RuntimeException) {
            Log.w(TAG, "Clipboard copy failed for Image API capsule", e)
            false
        }
        Toast.makeText(
            activity,
            if (copied) R.string.image_api_curl_copied else R.string.local_api_config_copy_failed,
            Toast.LENGTH_SHORT,
        ).show()
    }

    companion object {
        private const val TAG = "ImageApiStatusCapsule"
    }
}
