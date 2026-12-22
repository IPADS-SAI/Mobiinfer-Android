package com.mobiinfer.demo

import android.graphics.Bitmap
import android.net.Uri
import android.util.Log
import android.view.View
import android.widget.ImageView
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.lifecycle.lifecycleScope
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlin.math.roundToInt

/**
 * Snapshot returned when the user sends a staged image, carrying the lightweight
 * thumbnail so the composer can restore it seamlessly if an inline model
 * download is cancelled or model loading fails.
 */
internal data class ConsumedStagedImage(
    val uri: Uri,
    val spec: StagedImageSpec,
    val previewBitmap: Bitmap?,
)

/**
 * Coordinates staging an image in the Home screen composer strip above the
 * input bar: off-main preview decoding, replacement safety, UI rendering,
 * clearing on model/conversation transitions, and hand-off on Send.
 */
internal class ImageAttachmentCoordinator(
    private val activity: AppCompatActivity,
    private val layoutImageAttachment: View,
    private val ivStagedImageThumb: ImageView,
    private val progressStagedImage: View,
    private val tvStagedImageName: TextView,
    private val tvStagedImageMeta: TextView,
    private val onStateChanged: () -> Unit = {},
) {
    private val state = ImageAttachmentComposerState()
    private var previewJob: Job? = null
    private var stagedUri: Uri? = null
    private var stagedPreviewBitmap: Bitmap? = null

    val stage: ImageAttachmentStage
        get() = state.stage

    val stagedSpec: StagedImageSpec?
        get() = state.stagedSpec

    val isLoading: Boolean
        get() = state.isLoading

    val hasStagedImage: Boolean
        get() = state.hasStagedImage

    fun stageImage(uri: Uri, fromShare: Boolean = false) {
        previewJob?.cancel()
        detachThumbnailOnly()
        stagedUri = uri

        val token = state.beginStaging(uri.toString(), fromShare = fromShare)
        layoutImageAttachment.visibility = View.VISIBLE
        progressStagedImage.visibility = View.VISIBLE
        tvStagedImageName.text = activity.getString(R.string.image_attachment_loading)
        tvStagedImageMeta.text = ""
        onStateChanged()

        val targetThumbPx = computeThumbnailTargetPx()
        previewJob = activity.lifecycleScope.launch(Dispatchers.IO) {
            val selfJob = coroutineContext[Job]
            if (!fromShare) {
                MediaAttachmentHelper.takePersistableReadPermission(activity, uri)
            }
            val result = try {
                Result.success(
                    MediaAttachmentHelper.decodeStagedImagePreview(
                        context = activity,
                        uri = uri,
                        targetMaxPx = targetThumbPx,
                    )
                )
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                Log.e(TAG, "Failed to decode staged image preview", e)
                Result.failure(e)
            }

            withContext(Dispatchers.Main) {
                val preview = result.getOrNull()
                if (previewJob !== selfJob || activity.isDestroyed || activity.isFinishing) {
                    preview?.thumbnail?.recycle()
                    return@withContext
                }
                previewJob = null

                if (preview != null) {
                    val spec = StagedImageSpec(
                        uriString = uri.toString(),
                        displayName = preview.displayName,
                        width = preview.originalWidth,
                        height = preview.originalHeight,
                        fromShare = fromShare,
                    )
                    if (!state.completeStaging(token, spec)) {
                        preview.thumbnail.recycle()
                        return@withContext
                    }
                    stagedUri = uri
                    stagedPreviewBitmap = preview.thumbnail
                    renderReadyChip(spec, preview.thumbnail)
                    onStateChanged()
                } else {
                    if (!state.failStaging(token)) return@withContext
                    resetChipUi()
                    onStateChanged()
                    val errMsg = result.exceptionOrNull()?.message
                    val toastText = if (!errMsg.isNullOrBlank()) {
                        activity.getString(R.string.toast_image_failed, errMsg)
                    } else {
                        activity.getString(R.string.error_decode_image)
                    }
                    Toast.makeText(activity, toastText, Toast.LENGTH_SHORT).show()
                }
            }
        }
    }

    fun consumeForSend(): ConsumedStagedImage? {
        val spec = state.consumeForSend() ?: return null
        val uri = stagedUri ?: Uri.parse(spec.uriString)
        val bitmap = stagedPreviewBitmap
        previewJob?.cancel()
        previewJob = null
        // Detach from ImageView without recycling so PendingImageSubmission can
        // restore the preview if download/load is cancelled or fails.
        ivStagedImageThumb.setImageDrawable(null)
        stagedUri = null
        stagedPreviewBitmap = null
        layoutImageAttachment.visibility = View.GONE
        progressStagedImage.visibility = View.GONE
        onStateChanged()
        return ConsumedStagedImage(uri = uri, spec = spec, previewBitmap = bitmap)
    }

    fun restoreStagedImage(consumed: ConsumedStagedImage) {
        previewJob?.cancel()
        previewJob = null
        detachThumbnailOnly()
        state.restore(consumed.spec)
        stagedUri = consumed.uri
        stagedPreviewBitmap = consumed.previewBitmap
        renderReadyChip(consumed.spec, consumed.previewBitmap)
        onStateChanged()
    }

    fun clearStagedImage() {
        previewJob?.cancel()
        previewJob = null
        val changed = state.clear()
        val hadUi = layoutImageAttachment.visibility != View.GONE || stagedPreviewBitmap != null
        resetChipUi()
        if (changed || hadUi) {
            onStateChanged()
        }
    }

    fun clearIfIncompatibleModel(visionAvailable: Boolean, isImageMode: Boolean) {
        if (ImageAttachmentComposerState.shouldClearOnModelCapabilityChange(visionAvailable, isImageMode)) {
            clearStagedImage()
        }
    }

    fun clearForConversationReset() {
        clearStagedImage()
    }

    private fun renderReadyChip(spec: StagedImageSpec, thumbnail: Bitmap?) {
        layoutImageAttachment.visibility = View.VISIBLE
        progressStagedImage.visibility = View.GONE
        if (thumbnail != null && !thumbnail.isRecycled) {
            ivStagedImageThumb.setImageBitmap(thumbnail)
        } else {
            ivStagedImageThumb.setImageDrawable(null)
        }
        tvStagedImageName.text = spec.displayName
        tvStagedImageMeta.text = formatStagedMeta(spec)
    }

    private fun formatStagedMeta(spec: StagedImageSpec): String {
        val hint = activity.getString(R.string.image_attachment_hint)
        val dims = ImageAttachmentComposerState.formatResolutionLabel(spec.width, spec.height)
        return if (dims != null) {
            activity.getString(R.string.image_attachment_meta_with_dims, dims, hint)
        } else {
            hint
        }
    }

    private fun detachThumbnailOnly() {
        // Clear ImageView binding before dropping reference; avoid recycling a
        // bitmap that RenderThread may still reference in the current frame.
        ivStagedImageThumb.setImageDrawable(null)
        stagedPreviewBitmap = null
    }

    private fun resetChipUi() {
        detachThumbnailOnly()
        stagedUri = null
        layoutImageAttachment.visibility = View.GONE
        progressStagedImage.visibility = View.GONE
    }

    private fun computeThumbnailTargetPx(): Int {
        val density = activity.resources.displayMetrics.density
        return (THUMBNAIL_DP * density).roundToInt().coerceIn(96, 256)
    }

    companion object {
        private const val TAG = "ImageAttachmentCoord"
        private const val THUMBNAIL_DP = 48f
    }
}
