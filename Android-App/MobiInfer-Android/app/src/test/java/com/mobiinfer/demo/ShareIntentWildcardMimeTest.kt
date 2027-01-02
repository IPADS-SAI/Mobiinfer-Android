package com.mobiinfer.demo

import org.junit.Assert.assertEquals
import org.junit.Test

/**
 * Files apps (AOSP DocumentsUI, Files by Google) label a multi-file share whose
 * items share a top-level type but differ in subtype with a partial wildcard such
 * as `application/` + `*` (e.g. a PDF + a DOCX). The manifest filter matches it, so the
 * user sees MobiInfer in the share sheet; the share must not be rejected.
 */
class ShareIntentWildcardMimeTest {

    private val pkg = "com.mobiinfer.demo"

    @Test
    fun multiShareWithPartialWildcardBatchMimeResolvesPerItemDocument() {
        val pdf = "content://com.google.android.apps.nbu.files.provider/1/media/4411"
        val docx = "content://com.google.android.apps.nbu.files.provider/1/media/4412"
        val result = ShareIntentParser.parseRawMultiple(
            action = ShareIntentParser.ACTION_SEND_MULTIPLE,
            mimeType = "application/*",
            streamUris = listOf(pdf, docx),
            streamDisplayNames = listOf("report.pdf", "notes.docx"),
            appPackageName = pkg,
        )
        assertEquals(ShareIntentParser.ShareResult.Document(pdf, null, skippedCount = 1), result)
    }

    @Test
    fun singleShareWithPartialWildcardMimeFallsBackToDisplayName() {
        val uri = "content://com.example.mail.attachments/att/77"
        val result = ShareIntentParser.parseRaw(
            action = ShareIntentParser.ACTION_SEND,
            mimeType = "application/*",
            streamUri = uri,
            streamDisplayName = "contract.pdf",
            appPackageName = pkg,
        )
        assertEquals(ShareIntentParser.ShareResult.Document(uri, null), result)
    }

    @Test
    fun partialWildcardTriggersProviderMetadataLookup() {
        assertEquals(true, ShareIntentParser.isGenericMime("application/*"))
        assertEquals(true, ShareIntentParser.isGenericMime("*/*"))
        assertEquals(true, ShareIntentParser.isGenericMime("application/octet-stream"))
        assertEquals(false, ShareIntentParser.isGenericMime("application/pdf"))
        assertEquals(false, ShareIntentParser.isGenericMime("image/*"))
        assertEquals(false, ShareIntentParser.isGenericMime("text/*"))
    }
}
