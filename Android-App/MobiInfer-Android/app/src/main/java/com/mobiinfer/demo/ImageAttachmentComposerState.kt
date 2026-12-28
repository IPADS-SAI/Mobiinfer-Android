package com.mobiinfer.demo

/**
 * Pure-Kotlin metadata snapshot for an image currently staged in the chat
 * composer (before the user taps Send).
 */
internal data class StagedImageSpec(
    val uriString: String,
    val displayName: String,
    val width: Int,
    val height: Int,
    val fromShare: Boolean = false,
)

/**
 * Lifecycle stage of the composer's staged-image slot.
 */
internal sealed class ImageAttachmentStage {
    data object Empty : ImageAttachmentStage()

    data class Loading(
        val uriString: String,
        val fromShare: Boolean = false,
    ) : ImageAttachmentStage()

    data class Ready(
        val spec: StagedImageSpec,
    ) : ImageAttachmentStage()
}

internal enum class ImagePickSource {
    COMPOSER_PICKER,
    SHARE_INTENT,
    WELCOME_SUGGESTION,
}

internal enum class ImagePickHandling {
    STAGE_IN_COMPOSER,
    AUTO_SEND_WITH_PROMPT,
}

internal enum class SendBlockReason {
    BUSY,
    DOCUMENT_EXTRACTING,
    IMAGE_LOADING,
    EMPTY_INPUT,
    VISION_UNAVAILABLE,
}

internal sealed class ComposerSendAction {
    data class Blocked(val reason: SendBlockReason) : ComposerSendAction()

    data class SendImageGeneration(val prompt: String) : ComposerSendAction()

    data class SendStagedImage(
        val spec: StagedImageSpec,
        val prompt: String,
        val rawUserInput: String,
        val hasAttachedDocument: Boolean,
    ) : ComposerSendAction()

    data class SendTextOrDocument(
        val userMessage: String,
        val rawUserInput: String,
        val hasAttachedDocument: Boolean,
    ) : ComposerSendAction()
}

/**
 * Pure-Kotlin state machine and decision policies for the Home screen
 * image-with-text composer ("图文同发").
 *
 * Keeps all staging transitions, monotonic replacement guards, send-enable
 * rules, prompt resolution, model/conversation clearing policies, and
 * share-intent draft merging free of Android framework dependencies so every
 * branch can be verified directly under JVM unit tests.
 */
internal class ImageAttachmentComposerState {

    var stage: ImageAttachmentStage = ImageAttachmentStage.Empty
        private set

    private var loadToken: Long = 0L

    val stagedSpec: StagedImageSpec?
        get() = (stage as? ImageAttachmentStage.Ready)?.spec

    val isLoading: Boolean
        get() = stage is ImageAttachmentStage.Loading

    val hasStagedImage: Boolean
        get() = stage is ImageAttachmentStage.Ready

    val isActive: Boolean
        get() = stage !is ImageAttachmentStage.Empty

    /**
     * Begins staging a new image, invalidating any in-flight preview decode
     * and replacing any previously staged image.
     */
    fun beginStaging(uriString: String, fromShare: Boolean = false): Long {
        val token = ++loadToken
        stage = ImageAttachmentStage.Loading(uriString = uriString, fromShare = fromShare)
        return token
    }

    /**
     * Commits decoded image metadata if [token] still matches the active load.
     * Returns `false` when the decode was superseded or cleared.
     */
    fun completeStaging(token: Long, spec: StagedImageSpec): Boolean {
        if (token != loadToken || stage !is ImageAttachmentStage.Loading) return false
        stage = ImageAttachmentStage.Ready(spec)
        return true
    }

    /**
     * Clears the loading state if [token] still matches the active load.
     * Returns `false` when the load was already superseded or cleared.
     */
    fun failStaging(token: Long): Boolean {
        if (token != loadToken || stage !is ImageAttachmentStage.Loading) return false
        stage = ImageAttachmentStage.Empty
        return true
    }

    /**
     * Restores a previously consumed staged image (e.g. after cancelling an
     * inline model download prompt or recovering from a model load failure).
     */
    fun restore(spec: StagedImageSpec) {
        ++loadToken
        stage = ImageAttachmentStage.Ready(spec)
    }

    /**
     * Clears any staged or loading image and invalidates pending decode tokens.
     * Returns `true` if a non-empty stage was cleared.
     */
    fun clear(): Boolean {
        ++loadToken
        val hadContent = stage !is ImageAttachmentStage.Empty
        stage = ImageAttachmentStage.Empty
        return hadContent
    }

    /**
     * Atomically takes the ready [StagedImageSpec] for sending and resets the
     * composer slot to [ImageAttachmentStage.Empty].
     */
    fun consumeForSend(): StagedImageSpec? {
        val ready = (stage as? ImageAttachmentStage.Ready)?.spec ?: return null
        ++loadToken
        stage = ImageAttachmentStage.Empty
        return ready
    }

    /**
     * Clears the staged image when the newly selected model cannot accept
     * vision inputs (text-only model or text-to-image model). Switching
     * between two vision-capable models preserves the staged image.
     */
    fun clearIfIncompatibleModel(visionAvailable: Boolean, isImageMode: Boolean): Boolean {
        if (!shouldClearOnModelCapabilityChange(visionAvailable, isImageMode)) return false
        return clear()
    }

    /**
     * Clears the staged image when starting a new chat, clearing chat, or
     * switching conversations.
     */
    fun clearForConversationReset(): Boolean = clear()

    companion object {
        fun canSend(
            inputText: String,
            stage: ImageAttachmentStage,
            hasAttachedDocument: Boolean,
            isImageMode: Boolean,
            isBusy: Boolean,
            isDocumentExtracting: Boolean,
        ): Boolean {
            if (isBusy || isDocumentExtracting || stage is ImageAttachmentStage.Loading) {
                return false
            }
            val hasText = inputText.isNotBlank()
            if (isImageMode) {
                return hasText
            }
            return hasText || stage is ImageAttachmentStage.Ready || hasAttachedDocument
        }

        fun resolveImagePrompt(rawInput: String, defaultImagePrompt: String): String {
            val trimmed = rawInput.trim()
            return trimmed.ifEmpty { defaultImagePrompt }
        }

        fun resolvePickHandling(
            source: ImagePickSource,
            suggestionPrompt: String?,
        ): ImagePickHandling = when (source) {
            ImagePickSource.WELCOME_SUGGESTION ->
                if (!suggestionPrompt.isNullOrBlank()) {
                    ImagePickHandling.AUTO_SEND_WITH_PROMPT
                } else {
                    ImagePickHandling.STAGE_IN_COMPOSER
                }
            ImagePickSource.COMPOSER_PICKER,
            ImagePickSource.SHARE_INTENT -> ImagePickHandling.STAGE_IN_COMPOSER
        }

        fun shouldClearOnModelCapabilityChange(
            visionAvailable: Boolean,
            isImageMode: Boolean,
        ): Boolean = !visionAvailable || isImageMode

        fun resolveShareImageDraft(
            existingInput: String,
            companionText: String?,
            maxChars: Int = ShareIntentParser.MAX_SHARED_TEXT_CHARS,
        ): Pair<String, Boolean> {
            val companion = companionText?.trim().orEmpty()
            if (companion.isEmpty()) {
                return existingInput to false
            }
            return ShareIntentParser.mergeSharedTextIntoDraft(
                existingDraft = existingInput,
                sharedText = companion,
                maxChars = maxChars,
            )
        }

        fun resolveSendAction(
            rawInput: String,
            stage: ImageAttachmentStage,
            hasAttachedDocument: Boolean,
            isImageMode: Boolean,
            visionAvailable: Boolean,
            isBusy: Boolean,
            isDocumentExtracting: Boolean,
            defaultImagePrompt: String,
            defaultDocumentPrompt: String,
        ): ComposerSendAction {
            if (isBusy) return ComposerSendAction.Blocked(SendBlockReason.BUSY)
            if (isDocumentExtracting) return ComposerSendAction.Blocked(SendBlockReason.DOCUMENT_EXTRACTING)
            if (stage is ImageAttachmentStage.Loading) {
                return ComposerSendAction.Blocked(SendBlockReason.IMAGE_LOADING)
            }

            val trimmed = rawInput.trim()
            if (isImageMode) {
                return if (trimmed.isEmpty()) {
                    ComposerSendAction.Blocked(SendBlockReason.EMPTY_INPUT)
                } else {
                    ComposerSendAction.SendImageGeneration(trimmed)
                }
            }

            if (stage is ImageAttachmentStage.Ready) {
                if (!visionAvailable) {
                    return ComposerSendAction.Blocked(SendBlockReason.VISION_UNAVAILABLE)
                }
                val prompt = resolveImagePrompt(trimmed, defaultImagePrompt)
                return ComposerSendAction.SendStagedImage(
                    spec = stage.spec,
                    prompt = prompt,
                    rawUserInput = trimmed,
                    hasAttachedDocument = hasAttachedDocument,
                )
            }

            if (trimmed.isEmpty() && !hasAttachedDocument) {
                return ComposerSendAction.Blocked(SendBlockReason.EMPTY_INPUT)
            }

            val userMessage = trimmed.ifEmpty { defaultDocumentPrompt }
            return ComposerSendAction.SendTextOrDocument(
                userMessage = userMessage,
                rawUserInput = trimmed,
                hasAttachedDocument = hasAttachedDocument,
            )
        }

        fun formatResolutionLabel(width: Int, height: Int): String? =
            if (width > 0 && height > 0) "$width × $height" else null
    }
}
