package com.mobiinfer.demo

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class ImageAttachmentComposerTest {

    private val defaultImagePrompt = "Describe this image in detail and point out the key information."
    private val defaultDocPrompt = "Please summarize the key points of this document."

    private fun sampleSpec(
        uri: String = "content://media/external/images/media/101",
        name: String = "table_receipt.png",
        width: Int = 1920,
        height: Int = 1080,
        fromShare: Boolean = false,
    ) = StagedImageSpec(
        uriString = uri,
        displayName = name,
        width = width,
        height = height,
        fromShare = fromShare,
    )

    @Test
    fun canSendEnablesForNonBlankTextStagedImageOrDocumentAndBlocksLoadingOrBusy() {
        val ready = ImageAttachmentStage.Ready(sampleSpec())
        val loading = ImageAttachmentStage.Loading("content://media/external/images/media/101")

        assertFalse(
            ImageAttachmentComposerState.canSend(
                inputText = "   ",
                stage = ImageAttachmentStage.Empty,
                hasAttachedDocument = false,
                isImageMode = false,
                isBusy = false,
                isDocumentExtracting = false,
            )
        )
        assertTrue(
            ImageAttachmentComposerState.canSend(
                inputText = "What color is the shirt?",
                stage = ImageAttachmentStage.Empty,
                hasAttachedDocument = false,
                isImageMode = false,
                isBusy = false,
                isDocumentExtracting = false,
            )
        )
        assertTrue(
            ImageAttachmentComposerState.canSend(
                inputText = "",
                stage = ready,
                hasAttachedDocument = false,
                isImageMode = false,
                isBusy = false,
                isDocumentExtracting = false,
            )
        )
        assertTrue(
            ImageAttachmentComposerState.canSend(
                inputText = "   ",
                stage = ImageAttachmentStage.Empty,
                hasAttachedDocument = true,
                isImageMode = false,
                isBusy = false,
                isDocumentExtracting = false,
            )
        )
        assertFalse(
            ImageAttachmentComposerState.canSend(
                inputText = "Read row 3",
                stage = loading,
                hasAttachedDocument = false,
                isImageMode = false,
                isBusy = false,
                isDocumentExtracting = false,
            )
        )
        assertFalse(
            ImageAttachmentComposerState.canSend(
                inputText = "Read row 3",
                stage = ready,
                hasAttachedDocument = false,
                isImageMode = false,
                isBusy = true,
                isDocumentExtracting = false,
            )
        )
        assertFalse(
            ImageAttachmentComposerState.canSend(
                inputText = "Read row 3",
                stage = ready,
                hasAttachedDocument = false,
                isImageMode = false,
                isBusy = false,
                isDocumentExtracting = true,
            )
        )
        // Text-to-image mode requires explicit non-blank text even if an attachment flag is true.
        assertFalse(
            ImageAttachmentComposerState.canSend(
                inputText = "",
                stage = ready,
                hasAttachedDocument = true,
                isImageMode = true,
                isBusy = false,
                isDocumentExtracting = false,
            )
        )
        assertTrue(
            ImageAttachmentComposerState.canSend(
                inputText = "A ginger cat on the moon",
                stage = ImageAttachmentStage.Empty,
                hasAttachedDocument = false,
                isImageMode = true,
                isBusy = false,
                isDocumentExtracting = false,
            )
        )
    }

    @Test
    fun resolveImagePromptTrimsCustomQuestionAndFallsBackToDefaultWhenBlank() {
        assertEquals(
            "只识别表格第三行",
            ImageAttachmentComposerState.resolveImagePrompt("  只识别表格第三行 \n", defaultImagePrompt),
        )
        assertEquals(
            defaultImagePrompt,
            ImageAttachmentComposerState.resolveImagePrompt("", defaultImagePrompt),
        )
        assertEquals(
            defaultImagePrompt,
            ImageAttachmentComposerState.resolveImagePrompt("   \t\n  ", defaultImagePrompt),
        )
    }

    @Test
    fun replacementInvalidatesStalePreviewDecodesAndCommitsLatestImageOnly() {
        val state = ImageAttachmentComposerState()
        assertEquals(ImageAttachmentStage.Empty, state.stage)
        assertFalse(state.hasStagedImage)

        val firstToken = state.beginStaging("content://media/external/images/media/1")
        assertTrue(state.isLoading)
        assertFalse(state.hasStagedImage)

        // User picks a second image before the first decode finishes.
        val secondToken = state.beginStaging("content://media/external/images/media/2")
        assertTrue(secondToken > firstToken)

        val firstSpec = sampleSpec(uri = "content://media/external/images/media/1", name = "first.png")
        val secondSpec = sampleSpec(uri = "content://media/external/images/media/2", name = "second.jpg", width = 1280, height = 720)

        // Late completion or failure from the first decode must be ignored.
        assertFalse(state.completeStaging(firstToken, firstSpec))
        assertFalse(state.failStaging(firstToken))
        assertTrue(state.isLoading)

        // Second decode commits cleanly.
        assertTrue(state.completeStaging(secondToken, secondSpec))
        assertTrue(state.hasStagedImage)
        assertEquals(secondSpec, state.stagedSpec)

        // Picking a third image replaces the ready second image.
        val thirdToken = state.beginStaging("content://media/external/images/media/3", fromShare = true)
        assertTrue(state.isLoading)
        assertNull(state.stagedSpec)
        val thirdSpec = sampleSpec(uri = "content://media/external/images/media/3", name = "third.webp", fromShare = true)
        assertTrue(state.completeStaging(thirdToken, thirdSpec))
        assertEquals(thirdSpec, state.stagedSpec)
    }

    @Test
    fun clearingPoliciesHandleRemoveButtonConversationSwitchAndModelSwitch() {
        val state = ImageAttachmentComposerState()
        val spec = sampleSpec()

        // Manual remove button clears ready image and invalidates in-flight decode.
        val t1 = state.beginStaging(spec.uriString)
        assertTrue(state.clear())
        assertEquals(ImageAttachmentStage.Empty, state.stage)
        assertFalse(state.completeStaging(t1, spec))
        assertFalse(state.clear())

        // Vision-to-vision model switch preserves staged image.
        val t2 = state.beginStaging(spec.uriString)
        assertTrue(state.completeStaging(t2, spec))
        assertFalse(state.clearIfIncompatibleModel(visionAvailable = true, isImageMode = false))
        assertEquals(spec, state.stagedSpec)

        // Switching to a text-only model clears staged image.
        assertTrue(state.clearIfIncompatibleModel(visionAvailable = false, isImageMode = false))
        assertEquals(ImageAttachmentStage.Empty, state.stage)

        // Switching to text-to-image mode clears staged image even if visionAvailable flag were true.
        state.restore(spec)
        assertTrue(state.clearIfIncompatibleModel(visionAvailable = true, isImageMode = true))
        assertEquals(ImageAttachmentStage.Empty, state.stage)

        // New chat / conversation switch clears staged image.
        state.restore(spec)
        assertTrue(state.clearForConversationReset())
        assertEquals(ImageAttachmentStage.Empty, state.stage)
    }

    @Test
    fun consumeForSendAndRestorePreserveStagedImageAcrossDownloadCancelOrLoadError() {
        val state = ImageAttachmentComposerState()
        val spec = sampleSpec(name = "chart.png", width = 1600, height = 900)

        assertNull(state.consumeForSend())

        val token = state.beginStaging(spec.uriString)
        // Cannot consume while still decoding preview.
        assertNull(state.consumeForSend())

        assertTrue(state.completeStaging(token, spec))
        val consumed = state.consumeForSend()
        assertEquals(spec, consumed)
        assertEquals(ImageAttachmentStage.Empty, state.stage)
        assertNull(state.consumeForSend())

        // Restoring after download cancel or model load failure makes it Ready again.
        state.restore(consumed!!)
        assertTrue(state.hasStagedImage)
        assertEquals(spec, state.stagedSpec)
    }

    @Test
    fun pickHandlingStagesComposerAndShareIntentsWhilePreservingWelcomeSuggestionAutoSend() {
        assertEquals(
            ImagePickHandling.STAGE_IN_COMPOSER,
            ImageAttachmentComposerState.resolvePickHandling(
                source = ImagePickSource.COMPOSER_PICKER,
                suggestionPrompt = null,
            ),
        )
        assertEquals(
            ImagePickHandling.STAGE_IN_COMPOSER,
            ImageAttachmentComposerState.resolvePickHandling(
                source = ImagePickSource.SHARE_INTENT,
                suggestionPrompt = null,
            ),
        )
        assertEquals(
            ImagePickHandling.AUTO_SEND_WITH_PROMPT,
            ImageAttachmentComposerState.resolvePickHandling(
                source = ImagePickSource.WELCOME_SUGGESTION,
                suggestionPrompt = "这张图片里有什么",
            ),
        )
        assertEquals(
            ImagePickHandling.STAGE_IN_COMPOSER,
            ImageAttachmentComposerState.resolvePickHandling(
                source = ImagePickSource.WELCOME_SUGGESTION,
                suggestionPrompt = "   ",
            ),
        )
    }

    @Test
    fun shareImageDraftMergesCompanionTextSafelyWithoutDroppingExistingDraft() {
        assertEquals(
            "衣服是什么颜色" to false,
            ImageAttachmentComposerState.resolveShareImageDraft(
                existingInput = "",
                companionText = "  衣服是什么颜色  ",
            ),
        )
        assertEquals(
            "请帮我看一下\n\n表格第三行金额是多少" to false,
            ImageAttachmentComposerState.resolveShareImageDraft(
                existingInput = "请帮我看一下  ",
                companionText = "表格第三行金额是多少",
            ),
        )
        assertEquals(
            "existing draft" to false,
            ImageAttachmentComposerState.resolveShareImageDraft(
                existingInput = "existing draft",
                companionText = null,
            ),
        )
        assertEquals(
            "existing draft" to false,
            ImageAttachmentComposerState.resolveShareImageDraft(
                existingInput = "existing draft",
                companionText = "   ",
            ),
        )
        val (merged, truncated) = ImageAttachmentComposerState.resolveShareImageDraft(
            existingInput = "Draft",
            companionText = "1234567890",
            maxChars = 10,
        )
        assertEquals(10, merged.length)
        assertTrue(truncated)
    }

    @Test
    fun resolveSendActionCoversImageWithCustomTextFallbackDefaultDocComboAndBlocks() {
        val spec = sampleSpec()
        val ready = ImageAttachmentStage.Ready(spec)

        // Staged image + custom question -> SendStagedImage with trimmed custom prompt.
        assertEquals(
            ComposerSendAction.SendStagedImage(
                spec = spec,
                prompt = "只识别表格第三行",
                rawUserInput = "只识别表格第三行",
                hasAttachedDocument = false,
            ),
            ImageAttachmentComposerState.resolveSendAction(
                rawInput = "  只识别表格第三行 ",
                stage = ready,
                hasAttachedDocument = false,
                isImageMode = false,
                visionAvailable = true,
                isBusy = false,
                isDocumentExtracting = false,
                defaultImagePrompt = defaultImagePrompt,
                defaultDocumentPrompt = defaultDocPrompt,
            ),
        )

        // Staged image + empty input -> falls back to default image prompt.
        assertEquals(
            ComposerSendAction.SendStagedImage(
                spec = spec,
                prompt = defaultImagePrompt,
                rawUserInput = "",
                hasAttachedDocument = false,
            ),
            ImageAttachmentComposerState.resolveSendAction(
                rawInput = "   ",
                stage = ready,
                hasAttachedDocument = false,
                isImageMode = false,
                visionAvailable = true,
                isBusy = false,
                isDocumentExtracting = false,
                defaultImagePrompt = defaultImagePrompt,
                defaultDocumentPrompt = defaultDocPrompt,
            ),
        )

        // Staged image + attached document + custom text -> keeps both flags intact.
        assertEquals(
            ComposerSendAction.SendStagedImage(
                spec = spec,
                prompt = "Compare this chart with the PDF",
                rawUserInput = "Compare this chart with the PDF",
                hasAttachedDocument = true,
            ),
            ImageAttachmentComposerState.resolveSendAction(
                rawInput = "Compare this chart with the PDF",
                stage = ready,
                hasAttachedDocument = true,
                isImageMode = false,
                visionAvailable = true,
                isBusy = false,
                isDocumentExtracting = false,
                defaultImagePrompt = defaultImagePrompt,
                defaultDocumentPrompt = defaultDocPrompt,
            ),
        )

        // Staged image when vision becomes unavailable -> Blocked(VISION_UNAVAILABLE).
        assertEquals(
            ComposerSendAction.Blocked(SendBlockReason.VISION_UNAVAILABLE),
            ImageAttachmentComposerState.resolveSendAction(
                rawInput = "Describe",
                stage = ready,
                hasAttachedDocument = false,
                isImageMode = false,
                visionAvailable = false,
                isBusy = false,
                isDocumentExtracting = false,
                defaultImagePrompt = defaultImagePrompt,
                defaultDocumentPrompt = defaultDocPrompt,
            ),
        )

        // Loading preview -> Blocked(IMAGE_LOADING).
        assertEquals(
            ComposerSendAction.Blocked(SendBlockReason.IMAGE_LOADING),
            ImageAttachmentComposerState.resolveSendAction(
                rawInput = "Hello",
                stage = ImageAttachmentStage.Loading(spec.uriString),
                hasAttachedDocument = false,
                isImageMode = false,
                visionAvailable = true,
                isBusy = false,
                isDocumentExtracting = false,
                defaultImagePrompt = defaultImagePrompt,
                defaultDocumentPrompt = defaultDocPrompt,
            ),
        )

        // Document only with blank input -> uses default document question.
        assertEquals(
            ComposerSendAction.SendTextOrDocument(
                userMessage = defaultDocPrompt,
                rawUserInput = "",
                hasAttachedDocument = true,
            ),
            ImageAttachmentComposerState.resolveSendAction(
                rawInput = "",
                stage = ImageAttachmentStage.Empty,
                hasAttachedDocument = true,
                isImageMode = false,
                visionAvailable = false,
                isBusy = false,
                isDocumentExtracting = false,
                defaultImagePrompt = defaultImagePrompt,
                defaultDocumentPrompt = defaultDocPrompt,
            ),
        )

        // Empty input + no attachments -> Blocked(EMPTY_INPUT).
        assertEquals(
            ComposerSendAction.Blocked(SendBlockReason.EMPTY_INPUT),
            ImageAttachmentComposerState.resolveSendAction(
                rawInput = "  ",
                stage = ImageAttachmentStage.Empty,
                hasAttachedDocument = false,
                isImageMode = false,
                visionAvailable = true,
                isBusy = false,
                isDocumentExtracting = false,
                defaultImagePrompt = defaultImagePrompt,
                defaultDocumentPrompt = defaultDocPrompt,
            ),
        )

        // Text-to-image mode routes to SendImageGeneration.
        assertEquals(
            ComposerSendAction.SendImageGeneration("sunset over ocean"),
            ImageAttachmentComposerState.resolveSendAction(
                rawInput = " sunset over ocean ",
                stage = ImageAttachmentStage.Empty,
                hasAttachedDocument = false,
                isImageMode = true,
                visionAvailable = false,
                isBusy = false,
                isDocumentExtracting = false,
                defaultImagePrompt = defaultImagePrompt,
                defaultDocumentPrompt = defaultDocPrompt,
            ),
        )
    }

    @Test
    fun formatResolutionLabelAndThumbnailSampleSizeHandleNormalAndOversizedImages() {
        assertEquals("1920 × 1080", ImageAttachmentComposerState.formatResolutionLabel(1920, 1080))
        assertNull(ImageAttachmentComposerState.formatResolutionLabel(0, 1080))
        assertNull(ImageAttachmentComposerState.formatResolutionLabel(1920, -1))

        assertEquals(1, MediaAttachmentHelper.computeThumbnailSampleSize(120, 120, 144))
        assertEquals(4, MediaAttachmentHelper.computeThumbnailSampleSize(1080, 1920, 144))
        assertEquals(1, MediaAttachmentHelper.computeThumbnailSampleSize(0, 0, 144))

        // Decompression bomb (20,000 x 20,000) must be aggressively sampled by power of 2.
        val bombSample = MediaAttachmentHelper.computeThumbnailSampleSize(20_000, 20_000, 144)
        assertTrue("Expected power-of-two sample >= 64, got $bombSample", bombSample >= 64 && (bombSample and (bombSample - 1)) == 0)
        assertTrue(20_000 / bombSample <= 320)
    }
}
