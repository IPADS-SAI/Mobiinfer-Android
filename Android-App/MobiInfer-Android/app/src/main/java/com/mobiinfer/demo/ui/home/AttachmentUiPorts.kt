package com.mobiinfer.demo.ui.home

import android.graphics.Bitmap

/**
 * UI ports for the document and image attachment chips. Coordinators keep
 * extraction/decoding state and call these semantic operations; the Compose
 * composer projects the state into HomeInputBar.
 */
interface DocumentAttachmentUiPort {
    fun showExtracting(displayName: String?, extractingLabel: String)
    fun hideExtractingProgress()
    fun showReady(
        name: String,
        meta: String,
        expandLabel: String?,
        onExpand: (() -> Unit)?,
    )
    fun hide()
}

interface ImageAttachmentUiPort {
    fun isShowing(): Boolean
    fun showLoading(loadingLabel: String)
    fun showReady(name: String, meta: String, thumbnail: Bitmap?)
    fun clearThumbnail()
    fun hide()
}
