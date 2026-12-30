package com.mobiinfer.demo

import android.content.ClipData
import android.content.ClipDescription
import android.content.ClipboardManager
import android.content.Intent
import android.os.Build
import android.os.PersistableBundle
import android.util.Log
import android.widget.Toast
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import com.mobiinfer.demo.ui.home.HomeApiCapsuleState
import com.mobiinfer.demo.ui.home.HomeCapsuleDotState
import com.mobiinfer.demo.ui.home.LocalApiCapsuleUiPort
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
    private val uiPort: LocalApiCapsuleUiPort,
) {
    private var currentInfo: ImageLocalApiController.RunningInfo = ImageLocalApiController.RunningInfo()
    private var activeDialog: AlertDialog? = null
    private var stopping = false

    fun onTriggerClick() {
        if (currentInfo.running) {
            val intent = Intent(activity, ModelManagerActivity::class.java).apply {
                putExtra(ModelManagerActivity.EXTRA_OPEN_IMAGE_TAB, true)
            }
            activity.startActivity(intent)
        }
    }

    fun onCopyClick() = onCopyCurlClicked()

    fun onStopClick() = stopImageApiAsync()

    private fun stopImageApiAsync() {
        if (stopping) return
        stopping = true
        render(currentInfo)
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
            stopping = false
            uiPort.render(HomeApiCapsuleState(visible = false))
            return
        }
        val compactEndpoint = LocalApiStatusCapsule.formatCompactEndpoint(
            displayUrl = info.displayUrl,
            bindHost = info.bindHost,
            port = info.port,
        )
        val label = when {
            info.busy -> activity.getString(R.string.image_api_capsule_generating, compactEndpoint)
            info.totalRequests > 0L -> activity.getString(
                R.string.image_api_capsule_idle_count,
                compactEndpoint,
                info.totalRequests,
            )
            else -> activity.getString(R.string.image_api_capsule_idle, compactEndpoint)
        }
        val dotState = when {
            info.busy -> HomeCapsuleDotState.Serving
            info.lastStatusCode >= 400 -> HomeCapsuleDotState.Error
            else -> HomeCapsuleDotState.Idle
        }
        uiPort.render(
            HomeApiCapsuleState(
                visible = true,
                label = label,
                dotState = dotState,
                working = info.busy,
                actionsEnabled = !stopping,
            )
        )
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
