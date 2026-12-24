package com.mobiinfer.demo

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class ShareIntentParserTest {

    private val pkg = "com.mobiinfer.demo"

    @Test
    fun acceptsValidContentDocumentAndImageShares() {
        val pdfUri = "content://com.android.providers.downloads.documents/document/42"
        assertEquals(
            ShareIntentParser.ShareResult.Document(pdfUri, "application/pdf"),
            ShareIntentParser.parseRaw(
                action = ShareIntentParser.ACTION_SEND,
                mimeType = "application/pdf",
                streamUri = pdfUri,
                appPackageName = pkg
            )
        )

        val docxMime = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        val docxUri = "content://com.example.files.provider/docs/quarterly.docx"
        assertEquals(
            ShareIntentParser.ShareResult.Document(docxUri, docxMime),
            ShareIntentParser.parseRaw(
                action = ShareIntentParser.ACTION_SEND,
                mimeType = "$docxMime; charset=utf-8",
                streamUri = docxUri,
                appPackageName = pkg
            )
        )

        val txtUri = "content://com.example.notes.provider/share/notes.md"
        assertEquals(
            ShareIntentParser.ShareResult.Document(txtUri, "text/markdown"),
            ShareIntentParser.parseRaw(
                action = ShareIntentParser.ACTION_SEND,
                mimeType = "text/markdown; charset=UTF-8",
                streamUri = txtUri,
                appPackageName = pkg
            )
        )

        val imgUri = "content://media/external/images/media/1024"
        assertEquals(
            ShareIntentParser.ShareResult.Image(imgUri, "image/jpeg"),
            ShareIntentParser.parseRaw(
                action = ShareIntentParser.ACTION_SEND,
                mimeType = "image/jpeg",
                streamUri = imgUri,
                appPackageName = pkg
            )
        )
    }

    @Test
    fun resolvesGenericMimeBySafeDisplayNameOrUriExtensionAndRejectsExecutables() {
        val mdUri = "content://com.example.chat.fileprovider/external/9981"
        assertEquals(
            ShareIntentParser.ShareResult.Document(mdUri, "application/octet-stream"),
            ShareIntentParser.parseRaw(
                action = ShareIntentParser.ACTION_SEND,
                mimeType = "application/octet-stream",
                streamUri = mdUri,
                streamDisplayName = "architecture.md",
                appPackageName = pkg
            )
        )

        val pdfPathUri = "content://com.example.files/shared/annual%20report.PDF"
        assertEquals(
            ShareIntentParser.ShareResult.Document(pdfPathUri, null),
            ShareIntentParser.parseRaw(
                action = ShareIntentParser.ACTION_SEND,
                mimeType = "*/*",
                streamUri = pdfPathUri,
                appPackageName = pkg
            )
        )

        val pngPathUri = "content://com.example.files/shared/screenshot.png"
        assertEquals(
            ShareIntentParser.ShareResult.Image(pngPathUri, null),
            ShareIntentParser.parseRaw(
                action = ShareIntentParser.ACTION_SEND,
                mimeType = "application/octet-stream",
                streamUri = pngPathUri,
                appPackageName = pkg
            )
        )

        val apkUri = "content://com.example.files/shared/app.apk"
        assertEquals(
            ShareIntentParser.ShareResult.Rejected(ShareIntentParser.RejectionReason.UNSUPPORTED_TYPE),
            ShareIntentParser.parseRaw(
                action = ShareIntentParser.ACTION_SEND,
                mimeType = "application/octet-stream",
                streamUri = apkUri,
                streamDisplayName = "app.apk",
                appPackageName = pkg
            )
        )

        val audioUri = "content://media/external/audio/media/7"
        assertEquals(
            ShareIntentParser.ShareResult.Rejected(ShareIntentParser.RejectionReason.UNSUPPORTED_TYPE),
            ShareIntentParser.parseRaw(
                action = ShareIntentParser.ACTION_SEND,
                mimeType = "audio/mpeg",
                streamUri = audioUri,
                appPackageName = pkg
            )
        )
    }

    @Test
    fun shareAndDraftCapsKeepOnlyWholeSurrogatePairs() {
        val prefix = "a".repeat(ShareIntentParser.MAX_SHARED_TEXT_CHARS - 1)
        val text = prefix + "😳💕"
        val expected = ShareIntentParser.ShareResult.PlainText(prefix, wasTruncated = true)
        assertEquals(expected, ShareIntentParser.parseRaw(
            action = ShareIntentParser.ACTION_SEND,
            mimeType = "text/plain",
            sharedText = text,
            appPackageName = pkg,
        ))
        fun multi(uris: List<String>) = ShareIntentParser.parseRawMultiple(
            action = ShareIntentParser.ACTION_SEND_MULTIPLE,
            mimeType = if (uris.isEmpty()) "text/plain" else "image/*",
            streamUris = uris,
            sharedText = text,
            appPackageName = pkg,
        )
        assertEquals(expected, multi(emptyList()))
        val image = multi(listOf("content://media/external/images/media/101")) as ShareIntentParser.ShareResult.Image
        assertEquals(prefix, image.companionText)
        assertTrue(image.companionTextTruncated)
        assertEquals(prefix to true, ShareIntentParser.mergeSharedTextIntoDraft("", text))
        assertEquals("a\n\n" to true, ShareIntentParser.mergeSharedTextIntoDraft("a", "😳💕", 4))
        assertEquals("a\n\n😳" to true, ShareIntentParser.mergeSharedTextIntoDraft("a", "😳💕", 5))
    }

    @Test
    fun acceptsPlainTextShareWithTrimmingAndSafeLengthCap() {
        val normal = ShareIntentParser.parseRaw(
            action = ShareIntentParser.ACTION_SEND,
            mimeType = "text/plain",
            sharedText = "  Summarize this paragraph cleanly.  ",
            appPackageName = pkg
        )
        assertEquals(
            ShareIntentParser.ShareResult.PlainText("Summarize this paragraph cleanly.", wasTruncated = false),
            normal
        )

        val oversized = "A".repeat(ShareIntentParser.MAX_SHARED_TEXT_CHARS + 500)
        val capped = ShareIntentParser.parseRaw(
            action = ShareIntentParser.ACTION_SEND,
            mimeType = "text/plain",
            sharedText = oversized,
            appPackageName = pkg
        ) as ShareIntentParser.ShareResult.PlainText
        assertEquals(ShareIntentParser.MAX_SHARED_TEXT_CHARS, capped.text.length)
        assertTrue(capped.wasTruncated)

        assertEquals(
            ShareIntentParser.ShareResult.Rejected(ShareIntentParser.RejectionReason.EMPTY_PAYLOAD),
            ShareIntentParser.parseRaw(
                action = ShareIntentParser.ACTION_SEND,
                mimeType = "text/plain",
                sharedText = "   \n\t  ",
                appPackageName = pkg
            )
        )

        // Missing EXTRA_STREAM for image/pdf MIME must reject as EMPTY_PAYLOAD even if EXTRA_TEXT is set.
        assertEquals(
            ShareIntentParser.ShareResult.Rejected(ShareIntentParser.RejectionReason.EMPTY_PAYLOAD),
            ShareIntentParser.parseRaw(
                action = ShareIntentParser.ACTION_SEND,
                mimeType = "application/pdf",
                streamUri = null,
                sharedText = "not a pdf stream",
                appPackageName = pkg
            )
        )
    }

    @Test
    fun rejectsUnsafeUriSchemesAndAppPrivateUris() {
        val unsafeUris = listOf(
            "file:///sdcard/Download/secret.pdf",
            "file:///data/data/$pkg/shared_prefs/model_prefs.xml",
            "FILE:///etc/hosts",
            "https://example.com/report.pdf",
            "http://192.0.2.10/report.pdf",
            "android.resource://$pkg/raw/test",
            "javascript:alert(1)",
            "content:///missing-authority/doc.pdf",
            "content://com.example.files/doc.pdf\r\nInjected",
            "content://com.example.files/doc\u0000.pdf",
            "content://com.example.files/doc%00.pdf",
            "content://com.example.files/doc%2500.pdf",
            "content://com.example.files/doc%0d%0a.pdf",
            "content://com.example%00.files/doc.pdf",
            "content://com.example%2ffiles/doc.pdf",
            ""
        )
        for (uri in unsafeUris) {
            assertEquals(
                "Expected UNSAFE_URI_SCHEME for $uri",
                ShareIntentParser.ShareResult.Rejected(ShareIntentParser.RejectionReason.UNSAFE_URI_SCHEME),
                ShareIntentParser.parseRaw(
                    action = ShareIntentParser.ACTION_SEND,
                    mimeType = "application/pdf",
                    streamUri = uri,
                    appPackageName = pkg
                )
            )
        }

        val privateUris = listOf(
            "content://$pkg.fileprovider/generated_images/out.png",
            "content://$pkg%2efileprovider/generated_images/out.png",
            "content://$pkg%252efileprovider/generated_images/out.png",
            "content://spoof%40$pkg%2efileprovider/generated_images/out.png",
            "content://$pkg/files/secret.txt",
            "content://spoof@$pkg.fileprovider/generated_images/out.png",
            "content://COM.MOBIINFER.DEMO.FILEPROVIDER/a.pdf",
            "content://com.example.files/../../data/data/$pkg/shared_prefs/model_prefs.xml",
            "content://com.example.files/%2e%2e/%2e%2e/secret.pdf",
            "content://com.example.files/%252e%252e/secret.pdf",
            "content://com.example.files/data/data/$pkg/files/conversations/1.json",
            "content://com.example.files/data/user/0/$pkg/files/kv_snapshots/index.bin"
        )
        for (uri in privateUris) {
            assertEquals(
                "Expected APP_PRIVATE_URI for $uri",
                ShareIntentParser.ShareResult.Rejected(ShareIntentParser.RejectionReason.APP_PRIVATE_URI),
                ShareIntentParser.parseRaw(
                    action = ShareIntentParser.ACTION_SEND,
                    mimeType = "application/pdf",
                    streamUri = uri,
                    appPackageName = pkg
                )
            )
        }
    }

    @Test
    fun ignoresNonShareActionsHistoryRelaunchesAndConsumedIntents() {
        val validUri = "content://com.example.files/report.pdf"

        assertEquals(
            ShareIntentParser.ShareResult.Ignored,
            ShareIntentParser.parseRaw(
                action = "android.intent.action.MAIN",
                mimeType = "application/pdf",
                streamUri = validUri,
                appPackageName = pkg
            )
        )
        assertEquals(
            ShareIntentParser.ShareResult.Ignored,
            ShareIntentParser.parseRaw(
                action = "android.intent.action.VIEW",
                mimeType = "application/pdf",
                streamUri = validUri,
                appPackageName = pkg
            )
        )
        assertEquals(
            ShareIntentParser.ShareResult.Ignored,
            ShareIntentParser.parseRaw(
                action = ShareIntentParser.ACTION_SEND,
                flags = ShareIntentParser.FLAG_LAUNCHED_FROM_HISTORY,
                mimeType = "application/pdf",
                streamUri = validUri,
                appPackageName = pkg
            )
        )
        assertEquals(
            ShareIntentParser.ShareResult.Ignored,
            ShareIntentParser.parseRaw(
                action = ShareIntentParser.ACTION_SEND,
                alreadyConsumed = true,
                mimeType = "application/pdf",
                streamUri = validUri,
                appPackageName = pkg
            )
        )
    }

    @Test
    fun mergesSharedTextIntoDraftSafelyAndBoundsOversizedImageSampling() {
        assertEquals(
            "Hello" to false,
            ShareIntentParser.mergeSharedTextIntoDraft("", "Hello", maxChars = 100)
        )
        assertEquals(
            "Draft\n\nShared" to false,
            ShareIntentParser.mergeSharedTextIntoDraft("Draft  ", "Shared", maxChars = 100)
        )
        val (merged, truncated) = ShareIntentParser.mergeSharedTextIntoDraft(
            "Draft",
            "1234567890",
            maxChars = 10
        )
        assertEquals(10, merged.length)
        assertTrue(truncated)

        assertEquals(1, ShareIntentParser.computeBoundedSampleSize(1920, 1080))
        assertEquals(1, ShareIntentParser.computeBoundedSampleSize(4096, 4096))
        assertEquals(2, ShareIntentParser.computeBoundedSampleSize(8192, 4096))
        val bombSample = ShareIntentParser.computeBoundedSampleSize(20_000, 20_000)
        assertTrue("Sample size must be a power of 2", bombSample > 1 && (bombSample and (bombSample - 1)) == 0)
        assertTrue(20_000 / bombSample <= ShareIntentParser.MAX_IMAGE_DIMENSION)
        assertTrue((20_000L / bombSample) * (20_000L / bombSample) <= ShareIntentParser.MAX_IMAGE_PIXELS)
        assertEquals(1, ShareIntentParser.computeBoundedSampleSize(0, -5))
        assertFalse(DocumentTextExtractor.isSupportedExtension("apk"))
        assertTrue(DocumentTextExtractor.isSupportedExtension("pdf"))
        assertTrue(DocumentTextExtractor.isSupportedExtension(".docx"))
        assertTrue(DocumentTextExtractor.isSupportedExtension("md"))
    }

    @Test
    fun multiShareImportsFirstSupportedAttachmentCountsSkippedAndKeepsCompanionText() {
        val photos = listOf(
            "content://media/external/images/media/101",
            "content://media/external/images/media/102",
            "content://media/external/images/media/103"
        )
        val imageResult = ShareIntentParser.parseRawMultiple(
            action = ShareIntentParser.ACTION_SEND_MULTIPLE,
            mimeType = "image/*",
            streamUris = photos,
            sharedText = "  Describe this screenshot  ",
            appPackageName = pkg
        )
        assertEquals(
            ShareIntentParser.ShareResult.Image(
                uriString = photos[0],
                mimeType = "image/*",
                skippedCount = 2,
                companionText = "Describe this screenshot",
                companionTextTruncated = false
            ),
            imageResult
        )

        // Mixed generic batch: first item is unsupported (.apk), second is .pdf -> picks .pdf.
        val mixed = listOf(
            "content://com.example.files/shared/1",
            "content://com.example.files/shared/2",
            "content://com.example.files/shared/3"
        )
        val docResult = ShareIntentParser.parseRawMultiple(
            action = ShareIntentParser.ACTION_SEND_MULTIPLE,
            mimeType = "*/*",
            streamUris = mixed,
            streamMimeTypes = listOf("application/octet-stream", "application/pdf", "image/png"),
            streamDisplayNames = listOf("installer.apk", "spec.pdf", "diagram.png"),
            appPackageName = pkg
        )
        assertEquals(
            ShareIntentParser.ShareResult.Document(
                uriString = mixed[1],
                mimeType = "application/pdf",
                skippedCount = 2
            ),
            docResult
        )
    }

    @Test
    fun multiShareEnforcesMaxUriCapAndFailsClosedOnMaliciousUriInAnySlot() {
        // 25 valid URIs exceeds MAX_MULTI_SHARE_URIS (16): imports #0, skips 24.
        val manyUris = (1..25).map { "content://media/external/images/media/$it" }
        val capped = ShareIntentParser.parseRawMultiple(
            action = ShareIntentParser.ACTION_SEND_MULTIPLE,
            mimeType = "image/jpeg",
            streamUris = manyUris,
            totalStreamCount = manyUris.size,
            appPackageName = pkg
        ) as ShareIntentParser.ShareResult.Image
        assertEquals(manyUris.first(), capped.uriString)
        assertEquals(24, capped.skippedCount)

        // Own-authority or percent-encoded FileProvider URI in a later slot MUST reject the entire batch.
        assertEquals(
            ShareIntentParser.ShareResult.Rejected(ShareIntentParser.RejectionReason.APP_PRIVATE_URI),
            ShareIntentParser.parseRawMultiple(
                action = ShareIntentParser.ACTION_SEND_MULTIPLE,
                mimeType = "image/*",
                streamUris = listOf(
                    "content://media/external/images/media/1",
                    "content://$pkg%2efileprovider/generated_images/secret.png"
                ),
                appPackageName = pkg
            )
        )
        assertEquals(
            ShareIntentParser.ShareResult.Rejected(ShareIntentParser.RejectionReason.UNSAFE_URI_SCHEME),
            ShareIntentParser.parseRawMultiple(
                action = ShareIntentParser.ACTION_SEND_MULTIPLE,
                mimeType = "image/*",
                streamUris = listOf(
                    "content://media/external/images/media/1",
                    "file:///data/data/$pkg/shared_prefs/model_prefs.xml"
                ),
                appPackageName = pkg
            )
        )
        assertEquals(
            ShareIntentParser.ShareResult.Rejected(ShareIntentParser.RejectionReason.UNSAFE_URI_SCHEME),
            ShareIntentParser.parseRawMultiple(
                action = ShareIntentParser.ACTION_SEND_MULTIPLE,
                mimeType = "application/pdf",
                streamUris = listOf(
                    "content://com.example.files/a.pdf",
                    "content://com.example.files/b%00.pdf"
                ),
                appPackageName = pkg
            )
        )

        // History relaunch and already-consumed guards apply identically to ACTION_SEND_MULTIPLE.
        assertEquals(
            ShareIntentParser.ShareResult.Ignored,
            ShareIntentParser.parseRawMultiple(
                action = ShareIntentParser.ACTION_SEND_MULTIPLE,
                flags = ShareIntentParser.FLAG_LAUNCHED_FROM_HISTORY,
                mimeType = "image/*",
                streamUris = listOf("content://media/external/images/media/1"),
                appPackageName = pkg
            )
        )
        assertEquals(
            ShareIntentParser.ShareResult.Ignored,
            ShareIntentParser.parseRawMultiple(
                action = ShareIntentParser.ACTION_SEND_MULTIPLE,
                alreadyConsumed = true,
                mimeType = "image/*",
                streamUris = listOf("content://media/external/images/media/1"),
                appPackageName = pkg
            )
        )
        assertEquals(
            ShareIntentParser.ShareResult.Rejected(ShareIntentParser.RejectionReason.EMPTY_PAYLOAD),
            ShareIntentParser.parseRawMultiple(
                action = ShareIntentParser.ACTION_SEND_MULTIPLE,
                mimeType = "image/*",
                streamUris = emptyList(),
                appPackageName = pkg
            )
        )
    }
}
