package com.mobiinfer.demo.ui.home

import android.graphics.Bitmap
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.text.TextRange
import androidx.compose.ui.text.input.TextFieldValue
import com.mobiinfer.demo.R

/**
 * Compose-visible homepage state projected by MainActivity and the existing
 * coordinators. All mutations must happen on the main thread, matching the
 * legacy View updates and ListAdapter calls.
 */
internal class HomeUiStateHolder(versionLabel: String) {
    var topBar by mutableStateOf(
        HomeTopBarState(modelName = "", titleRes = R.string.app_title)
    )
    var localApiCapsule by mutableStateOf(HomeApiCapsuleState())
    var imageApiCapsule by mutableStateOf(HomeApiCapsuleState())
    var inputBar by mutableStateOf(
        HomeInputBarUiState(
            input = HomeInputFieldUiState(
                value = TextFieldValue(""),
                enabled = false,
                hintRes = R.string.hint_input,
                visible = true,
            )
        )
    )
    /** High-frequency microphone level read only by the recording HUD. */
    val holdToTalkLevel = mutableFloatStateOf(0f)
    var loading by mutableStateOf(HomeScreenLoadingState())
    var drawerVisible by mutableStateOf(false)
    var drawerContent by mutableStateOf(ConversationDrawerContentState())
    var drawerRoleBadge by mutableStateOf(HomeDrawerRoleBadge())
    var drawerCompactContext by mutableStateOf(HomeDrawerCompactContextState())
    var drawerVersionLabel by mutableStateOf(versionLabel)

    /** Callback currently bound to the document chip's expand-context action. */
    var documentExpandAction: (() -> Unit)? = null

    /** Invoked whenever composer text changes, like the old TextWatcher. */
    var onInputTextChanged: (() -> Unit)? = null

    val inputController: HomeInputBarController = HomeInputBarController(
        readValue = { inputBar.input.value },
        writeValue = { value -> updateInputValue(value) },
    )

    fun inputText(): String = inputBar.input.value.text

    fun updateInputValue(value: TextFieldValue) {
        inputBar = inputBar.copy(input = inputBar.input.copy(value = value))
        onInputTextChanged?.invoke()
    }

    fun setInputText(text: String, cursorAtEnd: Boolean = true) {
        val selection = if (cursorAtEnd) TextRange(text.length) else TextRange.Zero
        updateInputValue(TextFieldValue(text = text, selection = selection))
    }

    fun updateInput(transform: (HomeInputBarUiState) -> HomeInputBarUiState) {
        inputBar = transform(inputBar)
    }

    fun screenState(): HomeScreenState = HomeScreenState(
        topChrome = HomeTopChromeState(
            topBar = topBar,
            localApiCapsule = localApiCapsule,
            imageApiCapsule = imageApiCapsule,
        ),
        inputBar = inputBar,
        drawer = HomeDrawerUiState(
            conversations = drawerContent.conversations,
            selection = drawerContent.selection,
            roleBadge = drawerRoleBadge,
            compactContext = drawerCompactContext,
            versionLabel = drawerVersionLabel,
        ),
        loading = loading,
        drawerVisible = drawerVisible,
    )

    val documentUiPort: DocumentAttachmentUiPort = object : DocumentAttachmentUiPort {
        override fun showExtracting(displayName: String?, extractingLabel: String) {
            inputBar = inputBar.copy(
                document = HomeDocumentAttachmentUiState.Extracting(displayName)
            )
        }

        override fun hideExtractingProgress() = Unit

        override fun showReady(
            name: String,
            meta: String,
            expandLabel: String?,
            onExpand: (() -> Unit)?,
        ) {
            documentExpandAction = onExpand
            inputBar = inputBar.copy(
                document = HomeDocumentAttachmentUiState.Ready(
                    fileName = name,
                    meta = meta,
                    expandContextLabel = expandLabel,
                )
            )
        }

        override fun hide() {
            documentExpandAction = null
            inputBar = inputBar.copy(document = HomeDocumentAttachmentUiState.Hidden)
        }
    }

    val imageUiPort: ImageAttachmentUiPort = object : ImageAttachmentUiPort {
        override fun isShowing(): Boolean {
            val image = inputBar.image
            return image is HomeImageAttachmentUiState.Loading ||
                image is HomeImageAttachmentUiState.Ready
        }

        override fun showLoading(loadingLabel: String) {
            inputBar = inputBar.copy(image = HomeImageAttachmentUiState.Loading)
        }

        override fun showReady(name: String, meta: String, thumbnail: Bitmap?) {
            inputBar = inputBar.copy(
                image = HomeImageAttachmentUiState.Ready(
                    fileName = name,
                    meta = meta,
                    thumbnail = thumbnail,
                )
            )
        }

        override fun clearThumbnail() {
            val image = inputBar.image
            if (image is HomeImageAttachmentUiState.Ready) {
                inputBar = inputBar.copy(image = image.copy(thumbnail = null))
            }
        }

        override fun hide() {
            inputBar = inputBar.copy(image = HomeImageAttachmentUiState.Hidden)
        }
    }
}
