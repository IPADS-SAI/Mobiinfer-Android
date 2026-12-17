package com.mobiinfer.demo

import android.content.Intent
import android.net.Uri
import android.util.Log
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.core.view.GravityCompat
import androidx.drawerlayout.widget.DrawerLayout
import androidx.lifecycle.lifecycleScope
import com.google.android.material.textfield.TextInputEditText
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/**
 * Handles incoming `ACTION_SEND` / `ACTION_SEND_MULTIPLE` share intents on
 * [MainActivity]: immediately consumes the intent to prevent replay across
 * rotation, resolves provider metadata off the main thread when required, and
 * routes validated documents, images, and plain text to the chat UI.
 */
internal class ShareIntentCoordinator(
    private val activity: AppCompatActivity,
    private val drawerLayout: DrawerLayout,
    private val etInput: TextInputEditText,
    private val isBusyForShare: () -> Boolean,
    private val isImageMode: () -> Boolean,
    private val isSelectedModelVisionAvailable: () -> Boolean,
    private val setPendingImageQuestion: (String) -> Unit,
    private val onSharedDocument: (Uri) -> Unit,
    private val onSharedImage: (Uri) -> Unit,
) {
    fun handleIncomingShareIntent(incoming: Intent?) {
        val snapshot = ShareIntentParser.extractRawSnapshot(incoming) ?: return
        // Consume immediately on the UI thread before any async work so screen
        // rotation or activity recreation can never replay the shared payload.
        ShareIntentParser.consumeShareIntent(incoming)
        activity.setIntent(Intent(Intent.ACTION_MAIN))

        if (isBusyForShare()) {
            Toast.makeText(activity, R.string.share_busy_toast, Toast.LENGTH_SHORT).show()
            return
        }

        if (snapshot.needsProviderMetadataLookup) {
            activity.lifecycleScope.launch(Dispatchers.IO) {
                val result = ShareIntentParser.evaluateSnapshot(
                    snapshot = snapshot,
                    appPackageName = activity.packageName,
                    resolveStreamMimeType = { uri -> activity.contentResolver.getType(uri) },
                    resolveDisplayName = { uri -> MediaAttachmentHelper.getFileName(activity, uri) },
                )
                withContext(Dispatchers.Main) {
                    if (!activity.isDestroyed && !activity.isFinishing) {
                        applyShareResult(result)
                    }
                }
            }
        } else {
            val result = ShareIntentParser.evaluateSnapshot(
                snapshot = snapshot,
                appPackageName = activity.packageName,
            )
            applyShareResult(result)
        }
    }

    private fun applyShareResult(result: ShareIntentParser.ShareResult) {
        if (result is ShareIntentParser.ShareResult.Ignored) return
        if (drawerLayout.isDrawerOpen(GravityCompat.START)) {
            drawerLayout.closeDrawer(GravityCompat.START)
        }
        when (result) {
            is ShareIntentParser.ShareResult.Ignored -> Unit
            is ShareIntentParser.ShareResult.Document -> {
                if (isImageMode()) {
                    Toast.makeText(
                        activity,
                        R.string.share_doc_image_mode_unsupported_toast,
                        Toast.LENGTH_LONG,
                    ).show()
                    return
                }
                result.companionText?.let { companion ->
                    val existing = etInput.text?.toString().orEmpty()
                    val (merged, _) = ShareIntentParser.mergeSharedTextIntoDraft(existing, companion)
                    etInput.setText(merged)
                    etInput.setSelection(merged.length)
                }
                if (result.skippedCount > 0) {
                    Toast.makeText(
                        activity,
                        activity.getString(R.string.share_multiple_partial_toast, result.skippedCount),
                        Toast.LENGTH_LONG,
                    ).show()
                }
                RuntimeLogBuffer.log("share", "Accepted shared document (${result.mimeType ?: "ext"})")
                onSharedDocument(Uri.parse(result.uriString))
            }
            is ShareIntentParser.ShareResult.Image -> {
                if (!isSelectedModelVisionAvailable()) {
                    Toast.makeText(
                        activity,
                        R.string.share_image_vision_unsupported_toast,
                        Toast.LENGTH_LONG,
                    ).show()
                    return
                }
                result.companionText?.let { companion ->
                    val existing = etInput.text?.toString().orEmpty()
                    val (merged, _) = ShareIntentParser.mergeSharedTextIntoDraft(existing, companion)
                    setPendingImageQuestion(merged)
                    if (existing.isNotBlank()) {
                        etInput.text = null
                    }
                }
                if (result.skippedCount > 0) {
                    Toast.makeText(
                        activity,
                        activity.getString(R.string.share_multiple_partial_toast, result.skippedCount),
                        Toast.LENGTH_LONG,
                    ).show()
                }
                val uri = Uri.parse(result.uriString)
                RuntimeLogBuffer.log("share", "Accepted shared image (${result.mimeType ?: "ext"})")
                onSharedImage(uri)
            }
            is ShareIntentParser.ShareResult.PlainText -> {
                val existing = etInput.text?.toString().orEmpty()
                val (merged, mergedTruncated) =
                    ShareIntentParser.mergeSharedTextIntoDraft(existing, result.text)
                etInput.setText(merged)
                etInput.setSelection(merged.length)
                val toastRes = plainTextToastRes(
                    resultTruncated = result.wasTruncated,
                    mergedTruncated = mergedTruncated,
                )
                Toast.makeText(activity, toastRes, Toast.LENGTH_SHORT).show()
            }
            is ShareIntentParser.ShareResult.Rejected -> {
                Log.w(TAG, "Rejected incoming share intent: ${result.reason}")
                RuntimeLogBuffer.log("share", "Rejected share: ${result.reason}")
                Toast.makeText(activity, rejectionToastRes(result.reason), Toast.LENGTH_LONG).show()
            }
        }
    }

    companion object {
        private const val TAG = "ShareIntentCoordinator"

        internal fun plainTextToastRes(resultTruncated: Boolean, mergedTruncated: Boolean): Int =
            if (resultTruncated || mergedTruncated) {
                R.string.share_text_truncated_toast
            } else {
                R.string.share_text_imported_toast
            }

        internal fun rejectionToastRes(reason: ShareIntentParser.RejectionReason): Int =
            when (reason) {
                ShareIntentParser.RejectionReason.UNSAFE_URI_SCHEME,
                ShareIntentParser.RejectionReason.APP_PRIVATE_URI,
                ShareIntentParser.RejectionReason.MALFORMED_INTENT ->
                    R.string.share_rejected_unsafe_uri_toast
                ShareIntentParser.RejectionReason.UNSUPPORTED_TYPE ->
                    R.string.share_rejected_unsupported_toast
                ShareIntentParser.RejectionReason.EMPTY_PAYLOAD ->
                    R.string.share_rejected_empty_toast
            }
    }
}
