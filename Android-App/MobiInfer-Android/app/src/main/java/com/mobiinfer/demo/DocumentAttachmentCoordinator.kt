package com.mobiinfer.demo

import android.net.Uri
import android.util.Log
import android.view.View
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.lifecycle.lifecycleScope
import com.google.android.material.button.MaterialButton
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/**
 * Coordinates document attachment selection, off-main text extraction via
 * [DocumentTextExtractor], attachment chip rendering, and 1-tap context-window
 * auto-fit upgrades.
 *
 * Extracted from [MainActivity] with unidirectional view references.
 */
internal class DocumentAttachmentCoordinator(
    private val activity: AppCompatActivity,
    private val layoutDocumentAttachment: View,
    private val tvDocumentName: TextView,
    private val tvDocumentMeta: TextView,
    private val btnExpandDocumentContext: MaterialButton,
    private val progressDocumentExtract: View,
    private val loadedVisionSupportOverride: () -> Boolean?,
    private val isVideoSupported: () -> Boolean,
    private val onRouteToMedia: (Uri) -> Unit,
    private val onStateChanged: () -> Unit = {},
) {
    var attachedDocument: DocumentTextExtractor.ExtractedDocument? = null
        private set

    var isExtractingDocument: Boolean = false
        private set

    private var documentExtractJob: Job? = null

    fun handleSelectedDocument(uri: Uri) {
        documentExtractJob?.cancel()

        attachedDocument = null
        isExtractingDocument = true
        layoutDocumentAttachment.visibility = View.VISIBLE
        tvDocumentName.text = activity.getString(R.string.doc_extracting)
        tvDocumentMeta.text = ""
        btnExpandDocumentContext.visibility = View.GONE
        progressDocumentExtract.visibility = View.VISIBLE
        onStateChanged()

        val appCtx = activity.applicationContext
        documentExtractJob = activity.lifecycleScope.launch(Dispatchers.IO) {
            val selfJob = coroutineContext[Job]
            val displayName = MediaAttachmentHelper.getFileName(activity, uri)
            val rawSizeHint = MediaAttachmentHelper.getFileSize(activity, uri)
            val mimeType = try {
                activity.contentResolver.getType(uri)
            } catch (e: SecurityException) {
                Log.w(TAG, "Provider denied MIME lookup", e)
                null
            } catch (e: Exception) {
                Log.w(TAG, "Provider MIME lookup failed", e)
                null
            }
            val pickerRoute = MediaAttachmentHelper.classifyDocumentPickerRoute(mimeType, displayName)
            if (pickerRoute != MediaAttachmentHelper.DocumentPickerRoute.DOCUMENT) {
                val diskVisionAvailable = if (pickerRoute == MediaAttachmentHelper.DocumentPickerRoute.IMAGE) {
                    val selected = LlamaEngine.getSelectedModel(appCtx)
                    LlamaEngine.hasVisionSupport(appCtx, selected)
                } else {
                    false
                }
                withContext(Dispatchers.Main) {
                    if (documentExtractJob !== selfJob) return@withContext
                    resetDocumentChipState()
                    if (activity.isDestroyed || activity.isFinishing) return@withContext
                    val visionAvailable = loadedVisionSupportOverride() ?: diskVisionAvailable
                    when (resolveMediaPickAction(pickerRoute, visionAvailable, isVideoSupported())) {
                        MediaPickAction.ROUTE_IMAGE,
                        MediaPickAction.ROUTE_VIDEO -> onRouteToMedia(uri)
                        MediaPickAction.SHOW_VISION_UNAVAILABLE ->
                            Toast.makeText(
                                activity,
                                R.string.doc_image_vision_unavailable_toast,
                                Toast.LENGTH_LONG,
                            ).show()
                        MediaPickAction.SHOW_VIDEO_UNSUPPORTED ->
                            Toast.makeText(
                                activity,
                                R.string.video_understanding_unavailable,
                                Toast.LENGTH_LONG,
                            ).show()
                        MediaPickAction.EXTRACT_DOCUMENT -> Unit
                    }
                }
                return@launch
            }
            withContext(Dispatchers.Main) {
                if (documentExtractJob === selfJob && !activity.isDestroyed && !activity.isFinishing) {
                    tvDocumentName.text = displayName
                    tvDocumentMeta.text = activity.getString(R.string.doc_extracting)
                }
            }
            val currentContextSize = LlamaEngine.getContextSize(appCtx)
            val maxContextSize = LlamaEngine.getMaxContextSize(appCtx)
            val result = try {
                activity.contentResolver.openInputStream(uri)?.use { stream ->
                    DocumentTextExtractor.extract(
                        inputStream = stream,
                        fileName = displayName,
                        mimeType = mimeType,
                        rawSizeHint = rawSizeHint,
                        contextSizeTokens = currentContextSize,
                        maxModelContextSize = maxContextSize,
                    )
                } ?: DocumentTextExtractor.ExtractionResult.Failure(
                    DocumentTextExtractor.ExtractionErrorCode.CORRUPTED_FILE,
                    "Unable to open input stream",
                )
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                Log.e(TAG, "Document extraction failed for $displayName", e)
                DocumentTextExtractor.ExtractionResult.Failure(
                    DocumentTextExtractor.ExtractionErrorCode.CORRUPTED_FILE,
                    e.message,
                )
            }

            withContext(Dispatchers.Main) {
                if (documentExtractJob !== selfJob) return@withContext
                isExtractingDocument = false
                progressDocumentExtract.visibility = View.GONE
                when (result) {
                    is DocumentTextExtractor.ExtractionResult.Success -> {
                        val doc = result.document
                        attachedDocument = doc
                        renderAttachedDocumentChip(doc)
                        onStateChanged()
                        if (doc.wasTruncated && !activity.isDestroyed && !activity.isFinishing) {
                            val recommended = doc.recommendedContextSize
                            val toastMsg = if (recommended != null) {
                                activity.getString(
                                    R.string.doc_context_recommend_toast,
                                    DocumentTextExtractor.formatTokenCount(doc.estimatedOriginalTokens),
                                    DocumentTextExtractor.formatContextPreset(recommended),
                                )
                            } else {
                                activity.getString(
                                    R.string.doc_truncated_toast,
                                    doc.originalCharCount,
                                    DocumentTextExtractor.formatTokenCount(doc.estimatedOriginalTokens),
                                    doc.extractedCharCount,
                                    DocumentTextExtractor.formatTokenCount(doc.estimatedTokens),
                                )
                            }
                            Toast.makeText(activity, toastMsg, Toast.LENGTH_LONG).show()
                        }
                    }
                    is DocumentTextExtractor.ExtractionResult.Failure -> {
                        clearAttachedDocument()
                        if (!activity.isDestroyed && !activity.isFinishing) {
                            Toast.makeText(
                                activity,
                                activity.getString(errorMessageRes(result.code)),
                                Toast.LENGTH_LONG,
                            ).show()
                        }
                    }
                }
            }
        }
    }

    fun restoreAttachedDocument(doc: DocumentTextExtractor.ExtractedDocument) {
        attachedDocument = doc
        renderAttachedDocumentChip(doc)
        onStateChanged()
    }

    fun clearAttachedDocument() {
        documentExtractJob?.cancel()
        resetDocumentChipState()
    }

    private fun resetDocumentChipState() {
        documentExtractJob = null
        isExtractingDocument = false
        attachedDocument = null
        layoutDocumentAttachment.visibility = View.GONE
        btnExpandDocumentContext.visibility = View.GONE
        progressDocumentExtract.visibility = View.GONE
        onStateChanged()
    }

    fun refitAttachedDocumentIfNeeded() {
        val doc = attachedDocument ?: return
        val appCtx = activity.applicationContext
        val currentCtx = LlamaEngine.getContextSize(appCtx)
        val maxCtx = LlamaEngine.getMaxContextSize(appCtx)
        val refitted = doc.refitToContext(currentCtx, maxCtx)
        attachedDocument = refitted
        renderAttachedDocumentChip(refitted)
    }

    fun renderAttachedDocumentChip(doc: DocumentTextExtractor.ExtractedDocument) {
        layoutDocumentAttachment.visibility = View.VISIBLE
        progressDocumentExtract.visibility = View.GONE
        tvDocumentName.text = doc.fileName
        tvDocumentMeta.text = formatDocumentMeta(doc)
        val appCtx = activity.applicationContext
        val currentCtx = LlamaEngine.getContextSize(appCtx)
        val maxCtx = LlamaEngine.getMaxContextSize(appCtx)
        val autoFitLimit = if (LlamaEngine.usesQwen3VlV75Context(appCtx)) {
            ModelPrefsStore.QWEN3_VL_V75_DEFAULT
        } else {
            DocumentContextFit.MAX_AUTO_FIT_CONTEXT_TOKENS
        }
        val suggestion = DocumentContextFit.suggestContextFit(doc, currentCtx, maxCtx, autoFitLimit)
        if (suggestion != null) {
            btnExpandDocumentContext.text = activity.getString(
                R.string.doc_expand_context_action,
                suggestion.targetLabel,
            )
            btnExpandDocumentContext.visibility = View.VISIBLE
            btnExpandDocumentContext.setOnClickListener {
                applyDocumentContextFit(suggestion)
            }
        } else {
            btnExpandDocumentContext.visibility = View.GONE
            btnExpandDocumentContext.setOnClickListener(null)
        }
    }

    private fun applyDocumentContextFit(suggestion: DocumentContextFit.ContextFitSuggestion) {
        val appCtx = activity.applicationContext
        val maxCtx = LlamaEngine.getMaxContextSize(appCtx)
        val currentCtx = LlamaEngine.getContextSize(appCtx)
        val safeTarget = computeSafeContextFitTarget(
            suggestedTokens = suggestion.targetContextTokens,
            currentCtx = currentCtx,
            maxCtx = maxCtx,
        )
        if (safeTarget == null) {
            refitAttachedDocumentIfNeeded()
            return
        }
        LlamaEngine.setContextSize(appCtx, safeTarget)
        refitAttachedDocumentIfNeeded()
        if (!activity.isDestroyed && !activity.isFinishing) {
            Toast.makeText(
                activity,
                activity.getString(
                    R.string.doc_expand_context_applied_toast,
                    DocumentTextExtractor.formatContextPreset(safeTarget),
                ),
                Toast.LENGTH_SHORT,
            ).show()
        }
    }

    fun formatDocumentMeta(doc: DocumentTextExtractor.ExtractedDocument): String {
        val base = if (doc.pageCount != null && doc.pageCount > 0) {
            activity.getString(
                R.string.doc_meta_summary_pages,
                doc.format.label,
                doc.pageCount,
                DocumentTextExtractor.formatFileSize(doc.rawBytes),
                DocumentTextExtractor.formatTokenCount(doc.estimatedTokens),
            )
        } else {
            activity.getString(
                R.string.doc_meta_summary,
                doc.format.label,
                DocumentTextExtractor.formatFileSize(doc.rawBytes),
                DocumentTextExtractor.formatTokenCount(doc.estimatedTokens),
            )
        }
        return if (doc.wasTruncated) {
            base + "\n" + activity.getString(
                R.string.doc_meta_truncated,
                DocumentTextExtractor.formatTokenCount(doc.estimatedTokens),
                DocumentTextExtractor.formatTokenCount(doc.estimatedOriginalTokens),
            )
        } else {
            base
        }
    }

    internal enum class MediaPickAction {
        EXTRACT_DOCUMENT,
        ROUTE_IMAGE,
        SHOW_VISION_UNAVAILABLE,
        ROUTE_VIDEO,
        SHOW_VIDEO_UNSUPPORTED,
    }

    companion object {
        private const val TAG = "DocumentAttachmentCoord"

        internal fun resolveMediaPickAction(
            route: MediaAttachmentHelper.DocumentPickerRoute,
            visionAvailable: Boolean,
            videoSupported: Boolean,
        ): MediaPickAction = when (route) {
            MediaAttachmentHelper.DocumentPickerRoute.DOCUMENT -> MediaPickAction.EXTRACT_DOCUMENT
            MediaAttachmentHelper.DocumentPickerRoute.IMAGE ->
                if (visionAvailable) MediaPickAction.ROUTE_IMAGE else MediaPickAction.SHOW_VISION_UNAVAILABLE
            MediaAttachmentHelper.DocumentPickerRoute.VIDEO ->
                if (videoSupported) MediaPickAction.ROUTE_VIDEO else MediaPickAction.SHOW_VIDEO_UNSUPPORTED
        }

        internal fun errorMessageRes(code: DocumentTextExtractor.ExtractionErrorCode): Int =
            when (code) {
                DocumentTextExtractor.ExtractionErrorCode.UNSUPPORTED_FORMAT -> R.string.doc_err_unsupported
                DocumentTextExtractor.ExtractionErrorCode.FILE_TOO_LARGE -> R.string.doc_err_too_large
                DocumentTextExtractor.ExtractionErrorCode.ENCRYPTED_OR_PROTECTED -> R.string.doc_err_encrypted
                DocumentTextExtractor.ExtractionErrorCode.PDF_SCANNED_OR_IMAGE_ONLY -> R.string.doc_err_pdf_scanned
                DocumentTextExtractor.ExtractionErrorCode.EMPTY_CONTENT -> R.string.doc_err_empty
                DocumentTextExtractor.ExtractionErrorCode.CORRUPTED_FILE -> R.string.doc_err_corrupted
            }

        /**
         * Aligns [suggestedTokens] to the app's context-size step within
         * `[MIN_CONTEXT_SIZE, maxCtx]`, returning `null` if the aligned target
         * would not increase [currentCtx].
         */
        internal fun computeSafeContextFitTarget(
            suggestedTokens: Int,
            currentCtx: Int,
            maxCtx: Int,
        ): Int? {
            val safeTarget = PrefillProgress.alignContextSize(
                rawSize = suggestedTokens.coerceAtMost(maxCtx),
                minSize = ModelPrefsStore.MIN_CONTEXT_SIZE,
                maxSize = maxCtx,
                step = ModelPrefsStore.CONTEXT_SIZE_STEP,
            )
            return safeTarget.takeIf { it > currentCtx }
        }
    }
}
