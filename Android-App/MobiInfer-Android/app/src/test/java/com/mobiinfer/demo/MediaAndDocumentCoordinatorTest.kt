package com.mobiinfer.demo

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test
import java.io.ByteArrayInputStream

class MediaAndDocumentCoordinatorTest {

    @Test
    fun classifyMediaMimeCategorizesVideoImageEmptyAndUnsupported() {
        assertEquals(MediaAttachmentHelper.MediaKind.VIDEO, MediaAttachmentHelper.classifyMediaMime("video/mp4"))
        assertEquals(MediaAttachmentHelper.MediaKind.VIDEO, MediaAttachmentHelper.classifyMediaMime("  VIDEO/WEBM "))
        assertEquals(MediaAttachmentHelper.MediaKind.IMAGE, MediaAttachmentHelper.classifyMediaMime("image/png"))
        assertEquals(MediaAttachmentHelper.MediaKind.IMAGE, MediaAttachmentHelper.classifyMediaMime("Image/JPEG"))
        assertEquals(MediaAttachmentHelper.MediaKind.IMAGE, MediaAttachmentHelper.classifyMediaMime(""))
        assertEquals(MediaAttachmentHelper.MediaKind.IMAGE, MediaAttachmentHelper.classifyMediaMime("   "))
        assertEquals(MediaAttachmentHelper.MediaKind.IMAGE, MediaAttachmentHelper.classifyMediaMime(null))
        assertEquals(MediaAttachmentHelper.MediaKind.UNSUPPORTED, MediaAttachmentHelper.classifyMediaMime("application/pdf"))
        assertEquals(MediaAttachmentHelper.MediaKind.UNSUPPORTED, MediaAttachmentHelper.classifyMediaMime("audio/mpeg"))
        assertEquals(MediaAttachmentHelper.MediaKind.UNSUPPORTED, MediaAttachmentHelper.classifyMediaMime("image/svg+xml"))
        assertEquals(
            MediaAttachmentHelper.MediaKind.IMAGE,
            MediaAttachmentHelper.classifyMediaMime("application/octet-stream", "screenshot.PNG"),
        )
        assertEquals(
            MediaAttachmentHelper.MediaKind.IMAGE,
            MediaAttachmentHelper.classifyMediaMime("application/octet-stream", "photo.jpeg"),
        )
        assertEquals(
            MediaAttachmentHelper.MediaKind.VIDEO,
            MediaAttachmentHelper.classifyMediaMime("application/octet-stream", "clip.mp4"),
        )
        assertEquals(
            MediaAttachmentHelper.MediaKind.VIDEO,
            MediaAttachmentHelper.classifyMediaMime("", "recording.mov"),
        )
        assertEquals(
            MediaAttachmentHelper.MediaKind.UNSUPPORTED,
            MediaAttachmentHelper.classifyMediaMime("application/octet-stream", "notes.pdf"),
        )
    }

    @Test
    fun classifyDocumentPickerRouteRoutesImagesAndVideosWithExtensionFallback() {
        assertEquals(
            MediaAttachmentHelper.DocumentPickerRoute.IMAGE,
            MediaAttachmentHelper.classifyDocumentPickerRoute("image/png", "diagram.png"),
        )
        assertEquals(
            MediaAttachmentHelper.DocumentPickerRoute.IMAGE,
            MediaAttachmentHelper.classifyDocumentPickerRoute("image/jpeg", "photo.jpg"),
        )
        assertEquals(
            MediaAttachmentHelper.DocumentPickerRoute.IMAGE,
            MediaAttachmentHelper.classifyDocumentPickerRoute("image/webp", "sticker.webp"),
        )
        assertEquals(
            MediaAttachmentHelper.DocumentPickerRoute.IMAGE,
            MediaAttachmentHelper.classifyDocumentPickerRoute("application/octet-stream", "IMG_001.JPG"),
        )
        assertEquals(
            MediaAttachmentHelper.DocumentPickerRoute.IMAGE,
            MediaAttachmentHelper.classifyDocumentPickerRoute(null, "capture.heic"),
        )
        assertEquals(
            MediaAttachmentHelper.DocumentPickerRoute.VIDEO,
            MediaAttachmentHelper.classifyDocumentPickerRoute("video/mp4", "demo.mp4"),
        )
        assertEquals(
            MediaAttachmentHelper.DocumentPickerRoute.VIDEO,
            MediaAttachmentHelper.classifyDocumentPickerRoute("application/octet-stream", "demo.webm"),
        )
        assertEquals(
            MediaAttachmentHelper.DocumentPickerRoute.DOCUMENT,
            MediaAttachmentHelper.classifyDocumentPickerRoute("image/svg+xml", "vector.svg"),
        )
        assertEquals(
            MediaAttachmentHelper.DocumentPickerRoute.DOCUMENT,
            MediaAttachmentHelper.classifyDocumentPickerRoute("application/pdf", "paper.pdf"),
        )
        assertEquals(
            MediaAttachmentHelper.DocumentPickerRoute.DOCUMENT,
            MediaAttachmentHelper.classifyDocumentPickerRoute("application/octet-stream", "README.md"),
        )
        assertEquals(
            MediaAttachmentHelper.DocumentPickerRoute.DOCUMENT,
            MediaAttachmentHelper.classifyDocumentPickerRoute("", "Makefile"),
        )
    }

    @Test
    fun documentCoordinatorResolvesMediaPickActionsForVisionAndVideoCapabilities() {
        assertEquals(
            DocumentAttachmentCoordinator.MediaPickAction.ROUTE_IMAGE,
            DocumentAttachmentCoordinator.resolveMediaPickAction(
                route = MediaAttachmentHelper.DocumentPickerRoute.IMAGE,
                visionAvailable = true,
                videoSupported = false,
            ),
        )
        assertEquals(
            DocumentAttachmentCoordinator.MediaPickAction.SHOW_VISION_UNAVAILABLE,
            DocumentAttachmentCoordinator.resolveMediaPickAction(
                route = MediaAttachmentHelper.DocumentPickerRoute.IMAGE,
                visionAvailable = false,
                videoSupported = false,
            ),
        )
        assertEquals(
            DocumentAttachmentCoordinator.MediaPickAction.ROUTE_VIDEO,
            DocumentAttachmentCoordinator.resolveMediaPickAction(
                route = MediaAttachmentHelper.DocumentPickerRoute.VIDEO,
                visionAvailable = true,
                videoSupported = true,
            ),
        )
        assertEquals(
            DocumentAttachmentCoordinator.MediaPickAction.SHOW_VIDEO_UNSUPPORTED,
            DocumentAttachmentCoordinator.resolveMediaPickAction(
                route = MediaAttachmentHelper.DocumentPickerRoute.VIDEO,
                visionAvailable = true,
                videoSupported = false,
            ),
        )
        assertEquals(
            DocumentAttachmentCoordinator.MediaPickAction.EXTRACT_DOCUMENT,
            DocumentAttachmentCoordinator.resolveMediaPickAction(
                route = MediaAttachmentHelper.DocumentPickerRoute.DOCUMENT,
                visionAvailable = false,
                videoSupported = false,
            ),
        )
    }

    @Test
    fun computeScaledDimensionsClampsFloorAndHandlesInvalidScale() {
        assertEquals(640 to 480, MediaAttachmentHelper.computeScaledDimensions(1280, 960, 0.5f))
        assertEquals(1 to 1, MediaAttachmentHelper.computeScaledDimensions(2, 2, 0.01f))
        assertEquals(800 to 600, MediaAttachmentHelper.computeScaledDimensions(800, 600, 0f))
        assertEquals(800 to 600, MediaAttachmentHelper.computeScaledDimensions(800, 600, -0.5f))
        assertEquals(800 to 600, MediaAttachmentHelper.computeScaledDimensions(800, 600, Float.NaN))
        assertEquals(800 to 600, MediaAttachmentHelper.computeScaledDimensions(800, 600, Float.POSITIVE_INFINITY))
    }

    @Test
    fun readBoundedStreamEnforcesExactLimitAndMultiChunkReads() {
        val exactPayload = ByteArray(40 * 1024) { (it % 251).toByte() }
        val exactRead = MediaAttachmentHelper.readBoundedStream(
            ByteArrayInputStream(exactPayload),
            exactPayload.size.toLong(),
        )
        assertArrayEquals(exactPayload, exactRead)

        val overflowRead = MediaAttachmentHelper.readBoundedStream(
            ByteArrayInputStream(exactPayload),
            exactPayload.size.toLong() - 1L,
        )
        assertNull("Stream exceeding maxBytes must return null", overflowRead)

        assertArrayEquals(
            ByteArray(0),
            MediaAttachmentHelper.readBoundedStream(ByteArrayInputStream(ByteArray(0)), 0L),
        )
        assertNull(
            MediaAttachmentHelper.readBoundedStream(ByteArrayInputStream(byteArrayOf(1)), -1L),
        )
    }

    @Test
    fun documentErrorMessageResMapsAllExtractionErrorCodes() {
        assertEquals(
            R.string.doc_err_unsupported,
            DocumentAttachmentCoordinator.errorMessageRes(DocumentTextExtractor.ExtractionErrorCode.UNSUPPORTED_FORMAT),
        )
        assertEquals(
            R.string.doc_err_too_large,
            DocumentAttachmentCoordinator.errorMessageRes(DocumentTextExtractor.ExtractionErrorCode.FILE_TOO_LARGE),
        )
        assertEquals(
            R.string.doc_err_encrypted,
            DocumentAttachmentCoordinator.errorMessageRes(DocumentTextExtractor.ExtractionErrorCode.ENCRYPTED_OR_PROTECTED),
        )
        assertEquals(
            R.string.doc_err_pdf_scanned,
            DocumentAttachmentCoordinator.errorMessageRes(DocumentTextExtractor.ExtractionErrorCode.PDF_SCANNED_OR_IMAGE_ONLY),
        )
        assertEquals(
            R.string.doc_err_empty,
            DocumentAttachmentCoordinator.errorMessageRes(DocumentTextExtractor.ExtractionErrorCode.EMPTY_CONTENT),
        )
        assertEquals(
            R.string.doc_err_corrupted,
            DocumentAttachmentCoordinator.errorMessageRes(DocumentTextExtractor.ExtractionErrorCode.CORRUPTED_FILE),
        )
    }

    @Test
    fun computeSafeContextFitTargetAlignsCapsAndSkipsNonIncreasingTargets() {
        val aligned = DocumentAttachmentCoordinator.computeSafeContextFitTarget(
            suggestedTokens = 10_000,
            currentCtx = 4_096,
            maxCtx = 32_768,
        )
        assertEquals(10_240, aligned)

        val capped = DocumentAttachmentCoordinator.computeSafeContextFitTarget(
            suggestedTokens = 65_536,
            currentCtx = 4_096,
            maxCtx = 16_384,
        )
        assertEquals(16_384, capped)

        assertNull(
            DocumentAttachmentCoordinator.computeSafeContextFitTarget(
                suggestedTokens = 4_096,
                currentCtx = 4_096,
                maxCtx = 32_768,
            ),
        )
        assertNull(
            DocumentAttachmentCoordinator.computeSafeContextFitTarget(
                suggestedTokens = 2_048,
                currentCtx = 8_192,
                maxCtx = 32_768,
            ),
        )
    }

    @Test
    fun shareIntentCoordinatorMapsPlainTextAndRejectionToasts() {
        assertEquals(
            R.string.share_text_imported_toast,
            ShareIntentCoordinator.plainTextToastRes(resultTruncated = false, mergedTruncated = false),
        )
        assertEquals(
            R.string.share_text_truncated_toast,
            ShareIntentCoordinator.plainTextToastRes(resultTruncated = true, mergedTruncated = false),
        )
        assertEquals(
            R.string.share_text_truncated_toast,
            ShareIntentCoordinator.plainTextToastRes(resultTruncated = false, mergedTruncated = true),
        )
        assertEquals(
            R.string.share_text_truncated_toast,
            ShareIntentCoordinator.plainTextToastRes(resultTruncated = true, mergedTruncated = true),
        )

        assertEquals(
            R.string.share_rejected_unsafe_uri_toast,
            ShareIntentCoordinator.rejectionToastRes(ShareIntentParser.RejectionReason.UNSAFE_URI_SCHEME),
        )
        assertEquals(
            R.string.share_rejected_unsafe_uri_toast,
            ShareIntentCoordinator.rejectionToastRes(ShareIntentParser.RejectionReason.APP_PRIVATE_URI),
        )
        assertEquals(
            R.string.share_rejected_unsafe_uri_toast,
            ShareIntentCoordinator.rejectionToastRes(ShareIntentParser.RejectionReason.MALFORMED_INTENT),
        )
        assertEquals(
            R.string.share_rejected_unsupported_toast,
            ShareIntentCoordinator.rejectionToastRes(ShareIntentParser.RejectionReason.UNSUPPORTED_TYPE),
        )
        assertEquals(
            R.string.share_rejected_empty_toast,
            ShareIntentCoordinator.rejectionToastRes(ShareIntentParser.RejectionReason.EMPTY_PAYLOAD),
        )
    }

    @Test
    fun chatDialogsSanitizesConversationTitles() {
        assertNull(ChatDialogs.sanitizeConversationTitle(null))
        assertNull(ChatDialogs.sanitizeConversationTitle(""))
        assertNull(ChatDialogs.sanitizeConversationTitle("   \t\n  "))
        assertEquals("Project Notes", ChatDialogs.sanitizeConversationTitle("  Project Notes \n"))
    }
}
