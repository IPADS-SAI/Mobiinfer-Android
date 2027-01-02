@file:OptIn(androidx.compose.ui.ExperimentalComposeUiApi::class)

package com.mobiinfer.demo.ui.home

import android.graphics.Bitmap
import android.os.SystemClock
import android.view.View
import android.text.format.DateUtils
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.focusable
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.indication
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.interaction.PressInteraction
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.defaultMinSize
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.selection.toggleable
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.text.selection.LocalTextSelectionColors
import androidx.compose.foundation.text.selection.TextSelectionColors
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.LocalTextStyle
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.ripple
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.State
import androidx.compose.runtime.getValue
import androidx.compose.runtime.key
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.produceState
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.clipToBounds
import androidx.compose.ui.focus.FocusManager
import androidx.compose.ui.focus.FocusRequester
import androidx.compose.ui.focus.focusRequester
import androidx.compose.ui.focus.onFocusChanged
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.ColorFilter
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.input.key.Key
import androidx.compose.ui.input.key.KeyEventType
import androidx.compose.ui.input.key.key
import androidx.compose.ui.input.key.onKeyEvent
import androidx.compose.ui.input.key.type
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.layout.boundsInWindow
import androidx.compose.ui.layout.onGloballyPositioned
import androidx.compose.ui.platform.LocalFocusManager
import androidx.compose.ui.platform.LocalSoftwareKeyboardController
import androidx.compose.ui.platform.SoftwareKeyboardController
import androidx.compose.ui.res.colorResource
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.LiveRegionMode
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.clearAndSetSemantics
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.disabled
import androidx.compose.ui.semantics.liveRegion
import androidx.compose.ui.semantics.onClick
import androidx.compose.ui.semantics.role
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.TextRange
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.KeyboardCapitalization
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.input.TextFieldValue
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.annotation.DrawableRes
import androidx.annotation.StringRes
import com.mobiinfer.demo.HoldToTalkLevelView
import com.mobiinfer.demo.OmniVoiceSession
import kotlinx.coroutines.delay
import com.mobiinfer.demo.R
import kotlin.math.roundToInt

/**
 * Text state for the composer input field (`composer input field`).
 *
 * [value] carries text and selection so callers can preserve cursor position
 * across programmatic updates. [hintRes] must point at an existing string
 * resource (`hint_input`, `image_prompt_hint`, `h3_video_main_hint`).
 */
data class HomeInputFieldUiState(
    val value: TextFieldValue = TextFieldValue(""),
    val enabled: Boolean = false,
    val hintRes: Int = R.string.hint_input,
    val visible: Boolean = true,
)

/** Deep-thinking toggle (`btn_think`). Visibility follows model support. */
data class HomeThinkToggleUiState(
    val visible: Boolean = false,
    val checked: Boolean = false,
)

/** Web-search toggle (`btn_web_search`). Visibility follows chat model support. */
data class HomeWebSearchToggleUiState(
    val visible: Boolean = false,
    val checked: Boolean = false,
)

/**
 * Document attachment chip (`layout_document_attachment`).
 *
 * Legacy extraction failures clear the chip and show a toast from the caller,
 * so [Failed] renders nothing, same as [Hidden].
 */
sealed interface HomeDocumentAttachmentUiState {
    data object Hidden : HomeDocumentAttachmentUiState
    data object Failed : HomeDocumentAttachmentUiState
    data class Extracting(val fileName: String? = null) : HomeDocumentAttachmentUiState
    data class Ready(
        val fileName: String,
        val meta: String,
        val expandContextLabel: String? = null,
    ) : HomeDocumentAttachmentUiState
}

/**
 * Staged image chip (`layout_image_attachment`).
 *
 * Decode failures clear the chip and show a toast from the caller, so [Failed]
 * renders nothing, same as [Hidden].
 */
sealed interface HomeImageAttachmentUiState {
    data object Hidden : HomeImageAttachmentUiState
    data object Failed : HomeImageAttachmentUiState
    data object Loading : HomeImageAttachmentUiState
    data class Ready(
        val fileName: String,
        val meta: String,
        val thumbnail: Bitmap? = null,
    ) : HomeImageAttachmentUiState
}

/** Keyboard/voice toggle (`btn_voice_mode_toggle`) shown for duplex models. */
data class HomeVoiceModeToggleUiState(
    val visible: Boolean = false,
    val enabled: Boolean = false,
    val voiceInputActive: Boolean = false,
)

/** Labels used by the hold-to-talk button, matching legacy refresh precedence. */
enum class HomeHoldToTalkStatus {
    HOLD,
    RELEASE_TO_SEND,
    RELEASE_TO_CANCEL,
    PROCESSING,
}

/** Hold-to-talk button (`hold-to-talk button`), visible while voice input is on. */
data class HomeHoldToTalkUiState(
    val status: HomeHoldToTalkStatus = HomeHoldToTalkStatus.HOLD,
    val enabled: Boolean = true,
)

/** Recording HUD shown inside the composer while a held turn is active. */
data class HomeHoldToTalkHudUiState(
    val visible: Boolean = false,
    val cancelling: Boolean = false,
    val capped: Boolean = false,
    val startedAtElapsedRealtime: Long = 0L,
)

/**
 * Common state for the input-row icon buttons. [alpha] is supplied by the
 * caller because legacy code distinguishes 0.38 busy/disabled and 0.55 empty
 * send states.
 */
data class HomeInputIconButtonUiState(
    val visible: Boolean = true,
    val enabled: Boolean = false,
    val alpha: Float = 1f,
)

/** Send button (`btn_send`), kept clickable while busy to explain the wait. */
data class HomeSendButtonUiState(
    val visible: Boolean = true,
    val enabled: Boolean = true,
    val alpha: Float = 1f,
)

/**
 * Complete visual state of `card_input_bar`. The caller owns all business
 * decisions (visibility, enabled flags, alpha, canSend, duplex mode, attachment
 * stages) and projects them into this immutable snapshot.
 */
data class HomeInputBarUiState(
    val input: HomeInputFieldUiState = HomeInputFieldUiState(),
    val think: HomeThinkToggleUiState = HomeThinkToggleUiState(),
    val webSearch: HomeWebSearchToggleUiState = HomeWebSearchToggleUiState(),
    val document: HomeDocumentAttachmentUiState = HomeDocumentAttachmentUiState.Hidden,
    val image: HomeImageAttachmentUiState = HomeImageAttachmentUiState.Hidden,
    val voiceModeToggle: HomeVoiceModeToggleUiState = HomeVoiceModeToggleUiState(),
    val holdToTalk: HomeHoldToTalkUiState? = null,
    val holdToTalkHud: HomeHoldToTalkHudUiState = HomeHoldToTalkHudUiState(),
    val documentButton: HomeInputIconButtonUiState = HomeInputIconButtonUiState(),
    val imageButton: HomeInputIconButtonUiState = HomeInputIconButtonUiState(),
    val cameraButton: HomeInputIconButtonUiState = HomeInputIconButtonUiState(
        visible = false,
        enabled = false,
    ),
    val omniVoiceButton: HomeInputIconButtonUiState = HomeInputIconButtonUiState(
        visible = false,
        enabled = false,
    ),
    val videoCallButton: HomeInputIconButtonUiState = HomeInputIconButtonUiState(
        visible = false,
        enabled = false,
    ),
    val omniVideoCallButton: HomeInputIconButtonUiState = HomeInputIconButtonUiState(
        visible = false,
        enabled = true,
    ),
    val sendButton: HomeSendButtonUiState = HomeSendButtonUiState(),
)

/**
 * Events emitted by [HomeInputBar]. All handlers stay side-effect free; the
 * caller runs the existing state machines and updates [HomeInputBarUiState].
 *
 * [onHoldToTalkStart] mirrors the legacy touch-down path: release any stale
 * held turn, attempt to start a new one, and return true only when recording
 * actually began. The pressed ripple and 80dp cancel tracking only run while
 * that returns true.
 */
class HomeInputBarCallbacks(
    val onInputValueChange: (TextFieldValue) -> Unit = {},
    val onInputFocusChanged: (Boolean) -> Unit = {},
    val onThinkClick: () -> Unit = {},
    val onWebSearchClick: () -> Unit = {},
    val onRemoveDocumentClick: () -> Unit = {},
    val onExpandDocumentContextClick: () -> Unit = {},
    val onRemoveImageClick: () -> Unit = {},
    val onVoiceModeToggleClick: () -> Unit = {},
    val onHoldToTalkStart: () -> Boolean = { false },
    val onHoldToTalkCancelChanged: (Boolean) -> Unit = {},
    val onHoldToTalkEnd: (cancelled: Boolean) -> Unit = {},
    val onHoldToTalkClick: () -> Unit = {},
    val onDocumentClick: () -> Unit = {},
    val onImageClick: () -> Unit = {},
    val onCameraClick: () -> Unit = {},
    val onOmniVoiceClick: () -> Unit = {},
    val onVideoCallClick: () -> Unit = {},
    val onOmniVideoCallClick: () -> Unit = {},
    val onSendClick: () -> Unit = {},
    val onBarBoundsChanged: (android.graphics.Rect) -> Unit = {},
)

/**
 * Imperative handle for the composer text field and keyboard.
 *
 * Implements [ChatInputPort] so coordinators keep their existing contract when
 * text is hoisted into Compose state:
 * `remember { HomeInputBarController({ value }, { value = it }) }`.
 * With the default no-op text lambdas it can also be used only for focus and
 * keyboard control.
 */
class HomeInputBarController(
    private val readValue: () -> TextFieldValue = { TextFieldValue("") },
    private val writeValue: (TextFieldValue) -> Unit = {},
) : ChatInputPort {

    private var focusRequester: FocusRequester? = null
    private var focusManager: FocusManager? = null
    private var keyboardController: SoftwareKeyboardController? = null
    private val pendingFocusRequestState = mutableStateOf<Boolean?>(null)

    internal val pendingFocusRequest: Boolean?
        get() = pendingFocusRequestState.value

    internal fun attach(
        focusRequester: FocusRequester,
        focusManager: FocusManager,
        keyboardController: SoftwareKeyboardController?,
    ) {
        this.focusRequester = focusRequester
        this.focusManager = focusManager
        this.keyboardController = keyboardController
    }

    internal fun detach(focusRequester: FocusRequester) {
        if (this.focusRequester === focusRequester) {
            this.focusRequester = null
            this.focusManager = null
            this.keyboardController = null
        }
    }

    internal fun consumePendingFocusRequest() {
        pendingFocusRequestState.value = null
    }

    override fun getText(): String = readValue().text

    override fun setText(text: String) {
        writeValue(TextFieldValue(text = text, selection = TextRange.Zero))
    }

    override fun clearText() {
        writeValue(TextFieldValue(""))
    }

    override fun moveCursorToEnd() {
        val current = readValue()
        writeValue(
            TextFieldValue(
                text = current.text,
                selection = TextRange(current.text.length),
            )
        )
    }

    /**
     * Replaces the current selection with [text] and places the cursor after
     * it, matching the legacy voice-transcription insertion path.
     */
    fun replaceSelection(text: String) {
        val current = readValue()
        val start = current.selection.min.coerceIn(0, current.text.length)
        val end = current.selection.max.coerceIn(start, current.text.length)
        val updated = current.text.substring(0, start) + text + current.text.substring(end)
        writeValue(
            TextFieldValue(
                text = updated,
                selection = TextRange(start + text.length),
            )
        )
    }

    override fun clearFocus() {
        pendingFocusRequestState.value = null
        focusManager?.clearFocus()
    }

    override fun hideKeyboard() {
        keyboardController?.hide()
    }

    /**
     * Requests focus on the composer field. If the field is currently hidden
     * (for example while switching back from voice input), the request is
     * delivered once the field becomes visible and enabled.
     */
    fun requestFocus(showKeyboard: Boolean = false) {
        pendingFocusRequestState.value = showKeyboard
    }

    fun clearFocusAndHideKeyboard() {
        pendingFocusRequestState.value = null
        focusManager?.clearFocus()
        keyboardController?.hide()
    }
}

@Composable
fun rememberHomeInputBarController(): HomeInputBarController =
    remember { HomeInputBarController() }

@Composable
fun HomeInputBar(
    readState: () -> HomeInputBarUiState,
    callbacks: HomeInputBarCallbacks,
    modifier: Modifier = Modifier,
    controller: HomeInputBarController = rememberHomeInputBarController(),
    holdToTalkLevel: State<Float> = remember { mutableFloatStateOf(0f) },
) {
    val state = readState()
    val background = colorResource(R.color.chat_canvas)
    val textPrimary = colorResource(R.color.chat_text_primary)
    val textSecondary = colorResource(R.color.chat_text_secondary)
    val composerBg = colorResource(R.color.chat_composer_bg)
    val composerStroke = colorResource(R.color.chat_composer_stroke)
    val sendBg = colorResource(R.color.chat_send_bg)
    val sendIcon = colorResource(R.color.chat_send_icon)
    val focusRequester = remember { FocusRequester() }
    val focusManager = LocalFocusManager.current
    val keyboardController = LocalSoftwareKeyboardController.current

    DisposableEffect(controller, focusRequester, focusManager, keyboardController) {
        controller.attach(focusRequester, focusManager, keyboardController)
        onDispose { controller.detach(focusRequester) }
    }

    val pendingFocus = controller.pendingFocusRequest
    LaunchedEffect(pendingFocus, state.input.visible, state.input.enabled) {
        if (pendingFocus == null || !state.input.visible) return@LaunchedEffect
        controller.consumePendingFocusRequest()
        if (!state.input.enabled) return@LaunchedEffect
        try {
            focusRequester.requestFocus()
        } catch (_: IllegalStateException) {
            return@LaunchedEffect
        }
        if (pendingFocus) keyboardController?.show()
    }

    CompositionLocalProvider(LocalTextStyle provides TextStyle.Default) {
        Column(
            modifier = modifier
                .fillMaxWidth()
                .background(background)
                .onGloballyPositioned { coords ->
                    val bounds = coords.boundsInWindow()
                    callbacks.onBarBoundsChanged(
                        android.graphics.Rect(
                            bounds.left.roundToInt(),
                            bounds.top.roundToInt(),
                            bounds.right.roundToInt(),
                            bounds.bottom.roundToInt(),
                        )
                    )
                }
                .padding(start = 12.dp, top = 8.dp, end = 12.dp, bottom = 12.dp),
        ) {
            if (state.think.visible || state.webSearch.visible) {
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(bottom = 6.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    if (state.think.visible) {
                        CapabilityToggleButton(
                            checked = state.think.checked,
                            labelRes = R.string.think_toggle,
                            iconRes = R.drawable.ic_lightbulb,
                            modifier = Modifier.homeResourceId("btn_think"),
                            onClick = callbacks.onThinkClick,
                        )
                    }
                    if (state.webSearch.visible) {
                        if (state.think.visible) Spacer(Modifier.width(8.dp))
                        CapabilityToggleButton(
                            checked = state.webSearch.checked,
                            labelRes = R.string.web_search_toggle,
                            iconRes = R.drawable.ic_web,
                            modifier = Modifier.homeResourceId("btn_web_search"),
                            onClick = callbacks.onWebSearchClick,
                        )
                    }
                }
            }

            when (val document = state.document) {
                is HomeDocumentAttachmentUiState.Extracting -> {
                    val extractingLabel = stringResource(R.string.doc_extracting)
                    DocumentAttachmentChip(
                        title = document.fileName ?: extractingLabel,
                        meta = if (document.fileName == null) "" else extractingLabel,
                        extracting = true,
                        expandContextLabel = null,
                        onExpandContext = callbacks.onExpandDocumentContextClick,
                        onRemove = callbacks.onRemoveDocumentClick,
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(bottom = 6.dp),
                    )
                }
                is HomeDocumentAttachmentUiState.Ready -> {
                    DocumentAttachmentChip(
                        title = document.fileName,
                        meta = document.meta,
                        extracting = false,
                        expandContextLabel = document.expandContextLabel?.takeIf { it.isNotEmpty() },
                        onExpandContext = callbacks.onExpandDocumentContextClick,
                        onRemove = callbacks.onRemoveDocumentClick,
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(bottom = 6.dp),
                    )
                }
                HomeDocumentAttachmentUiState.Hidden,
                HomeDocumentAttachmentUiState.Failed -> Unit
            }

            when (val image = state.image) {
                HomeImageAttachmentUiState.Loading -> {
                    ImageAttachmentChip(
                        title = stringResource(R.string.image_attachment_loading),
                        meta = "",
                        thumbnail = null,
                        loading = true,
                        onRemove = callbacks.onRemoveImageClick,
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(bottom = 6.dp),
                    )
                }
                is HomeImageAttachmentUiState.Ready -> {
                    ImageAttachmentChip(
                        title = image.fileName,
                        meta = image.meta,
                        thumbnail = image.thumbnail,
                        loading = false,
                        onRemove = callbacks.onRemoveImageClick,
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(bottom = 6.dp),
                    )
                }
                HomeImageAttachmentUiState.Hidden,
                HomeImageAttachmentUiState.Failed -> Unit
            }

            val hud = state.holdToTalkHud
            if (hud.visible) {
                HoldToTalkHud(
                    state = hud,
                    holdToTalkLevel = holdToTalkLevel,
                    modifier = Modifier
                        .align(Alignment.CenterHorizontally)
                        .padding(bottom = 8.dp),
                )
            }

            val composerShape = RoundedCornerShape(26.dp)
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .clip(composerShape)
                    .background(composerBg, composerShape)
                    .border(1.dp, composerStroke, composerShape)
                    .padding(horizontal = 6.dp, vertical = 4.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                if (state.voiceModeToggle.visible) {
                    InputIconButton(
                        iconRes = if (state.voiceModeToggle.voiceInputActive) {
                            R.drawable.ic_keyboard
                        } else {
                            R.drawable.ic_mic
                        },
                        contentDescriptionRes = if (state.voiceModeToggle.voiceInputActive) {
                            R.string.omni_wechat_switch_keyboard
                        } else {
                            R.string.omni_wechat_switch_voice
                        },
                        tint = textSecondary,
                        width = 48.dp,
                        height = 48.dp,
                        enabled = state.voiceModeToggle.enabled,
                        alpha = 1f,
                        onClick = callbacks.onVoiceModeToggleClick,
                        modifier = Modifier.homeResourceId("btn_voice_toggle"),
                    )
                }

                if (state.input.visible) {
                    InputTextField(
                        state = state.input,
                        callbacks = callbacks,
                        focusRequester = focusRequester,
                        modifier = Modifier.weight(1f),
                    )
                }

                val holdToTalk = state.holdToTalk
                if (holdToTalk != null) {
                    HoldToTalkButton(
                        state = holdToTalk,
                        callbacks = callbacks,
                        modifier = Modifier.weight(1f).homeResourceId("btn_hold_to_talk"),
                    )
                }

                ButtonStateIcon(
                    state = state.documentButton,
                    iconRes = R.drawable.ic_document,
                    contentDescriptionRes = R.string.add_document,
                    tint = textSecondary,
                    width = 40.dp,
                    height = 40.dp,
                    onClick = callbacks.onDocumentClick,
                    modifier = Modifier.homeResourceId(
                        if (state.imageButton.visible) "btn_document" else "btn_attach",
                    ),
                    endMargin = 2.dp,
                )
                ButtonStateIcon(
                    state = state.imageButton,
                    iconRes = R.drawable.ic_image,
                    contentDescriptionRes = R.string.add_image,
                    tint = textSecondary,
                    width = 40.dp,
                    height = 40.dp,
                    onClick = callbacks.onImageClick,
                    modifier = Modifier.homeResourceId("btn_attach"),
                    endMargin = 2.dp,
                )
                ButtonStateIcon(
                    state = state.cameraButton,
                    iconRes = R.drawable.ic_camera,
                    contentDescriptionRes = R.string.live_camera_title,
                    tint = textSecondary,
                    width = 44.dp,
                    height = 48.dp,
                    onClick = callbacks.onCameraClick,
                )
                ButtonStateIcon(
                    state = state.omniVoiceButton,
                    iconRes = R.drawable.ic_mic,
                    contentDescriptionRes = R.string.omni_voice_title,
                    tint = textSecondary,
                    width = 44.dp,
                    height = 48.dp,
                    onClick = callbacks.onOmniVoiceClick,
                )
                ButtonStateIcon(
                    state = state.videoCallButton,
                    iconRes = R.drawable.ic_videocam,
                    contentDescriptionRes = R.string.omni_video_call_entry,
                    tint = textPrimary,
                    width = 44.dp,
                    height = 48.dp,
                    onClick = callbacks.onVideoCallClick,
                )
                ButtonStateIcon(
                    state = state.omniVideoCallButton,
                    iconRes = R.drawable.ic_videocam,
                    contentDescriptionRes = R.string.omni_wechat_call,
                    tint = textPrimary,
                    width = 48.dp,
                    height = 48.dp,
                    onClick = callbacks.onOmniVideoCallClick,
                )
                if (state.sendButton.visible) {
                    val sendInteraction = remember { MutableInteractionSource() }
                    val sendDescription = stringResource(R.string.send)
                    Box(
                        modifier = Modifier
                            .homeResourceId("btn_send")
                            .size(48.dp)
                            .alpha(state.sendButton.alpha)
                            .clickable(
                                enabled = state.sendButton.enabled,
                                interactionSource = sendInteraction,
                                indication = ripple(
                                    bounded = false,
                                    color = textPrimary.copy(alpha = 0.16f),
                                ),
                                role = Role.Button,
                                onClick = callbacks.onSendClick,
                            )
                            .semantics { contentDescription = sendDescription },
                        contentAlignment = Alignment.Center,
                    ) {
                        Box(
                            modifier = Modifier
                                .size(36.dp)
                                .clip(CircleShape)
                                .background(sendBg),
                            contentAlignment = Alignment.Center,
                        ) {
                            Image(
                                painter = painterResource(R.drawable.ic_arrow_up),
                                contentDescription = null,
                                colorFilter = ColorFilter.tint(sendIcon),
                                modifier = Modifier.size(18.dp),
                            )
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun CapabilityToggleButton(
    checked: Boolean,
    @StringRes labelRes: Int,
    @DrawableRes iconRes: Int,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val activeBg = colorResource(R.color.chat_chip_active_bg)
    val activeText = colorResource(R.color.chat_chip_active_text)
    val inactiveStroke = colorResource(R.color.chat_chip_stroke)
    val inactiveText = colorResource(R.color.chat_chip_text)
    val shape = RoundedCornerShape(16.dp)
    val containerColor = if (checked) activeBg else Color.Transparent
    val strokeColor = if (checked) activeBg else inactiveStroke
    val contentColor = if (checked) activeText else inactiveText
    val label = stringResource(labelRes)
    val interactionSource = remember { MutableInteractionSource() }

    Box(
        modifier = modifier
            .defaultMinSize(minWidth = 48.dp, minHeight = 48.dp)
            .toggleable(
                value = checked,
                interactionSource = interactionSource,
                indication = ripple(color = inactiveText.copy(alpha = 0.14f)),
                role = Role.Button,
                onValueChange = { onClick() },
            )
            .semantics { contentDescription = label },
        contentAlignment = Alignment.Center,
    ) {
        Row(
            modifier = Modifier
                .height(32.dp)
                .clip(shape)
                .background(containerColor, shape)
                .border(1.dp, strokeColor, shape)
                .padding(horizontal = 11.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Image(
                painter = painterResource(iconRes),
                contentDescription = null,
                colorFilter = ColorFilter.tint(contentColor),
                modifier = Modifier.size(14.dp),
            )
            Spacer(Modifier.width(5.dp))
            Text(
                text = label,
                color = contentColor,
                fontSize = 12.sp,
                fontWeight = FontWeight.Medium,
                letterSpacing = 0.1.sp,
                maxLines = 1,
                modifier = Modifier.clearAndSetSemantics {},
            )
        }
    }
}

@Composable
private fun DocumentAttachmentChip(
    title: String,
    meta: String,
    extracting: Boolean,
    expandContextLabel: String?,
    onExpandContext: () -> Unit,
    onRemove: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val containerColor = colorResource(R.color.chat_composer_bg)
    val strokeColor = colorResource(R.color.chat_composer_stroke)
    val contentColor = colorResource(R.color.chat_text_primary)
    val secondaryColor = colorResource(R.color.chat_text_secondary)
    val surfaceVariant = colorResource(R.color.chat_hairline)
    val shape = RoundedCornerShape(14.dp)

    Row(
        modifier = modifier
            .background(containerColor, shape)
            .border(1.dp, strokeColor, shape)
            .padding(start = 12.dp, top = 8.dp, end = 6.dp, bottom = 8.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Image(
            painter = painterResource(R.drawable.ic_document),
            contentDescription = null,
            modifier = Modifier.size(20.dp),
            colorFilter = ColorFilter.tint(secondaryColor),
        )
        Spacer(Modifier.width(10.dp))
        Column(modifier = Modifier.weight(1f)) {
            Text(
                text = title,
                color = contentColor,
                fontSize = 13.sp,
                fontWeight = FontWeight.Bold,
                maxLines = 1,
                overflow = TextOverflow.MiddleEllipsis,
                modifier = Modifier.fillMaxWidth(),
            )
            Text(
                text = meta,
                color = secondaryColor,
                fontSize = 11.sp,
                maxLines = 2,
                overflow = TextOverflow.Ellipsis,
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(top = 2.dp),
            )
            if (expandContextLabel != null) {
                TonalChipButton(
                    text = expandContextLabel,
                    onClick = onExpandContext,
                    modifier = Modifier.padding(top = 6.dp),
                )
            }
            if (extracting) {
                LinearProgressIndicator(
                    modifier = Modifier
                        .padding(top = 4.dp)
                        .fillMaxWidth()
                        .height(3.dp)
                        .clip(RoundedCornerShape(2.dp)),
                    color = contentColor,
                    trackColor = surfaceVariant,
                    strokeCap = StrokeCap.Round,
                    gapSize = 0.dp,
                )
            }
        }
        Spacer(Modifier.width(4.dp))
        InputIconButton(
            iconRes = R.drawable.ic_close,
            contentDescriptionRes = R.string.doc_remove,
            tint = secondaryColor,
            width = 32.dp,
            height = 32.dp,
            enabled = true,
            alpha = 1f,
            onClick = onRemove,
        )
    }
}

@Composable
private fun TonalChipButton(
    text: String,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val containerColor = colorResource(R.color.chat_user_bubble)
    val contentColor = colorResource(R.color.chat_text_primary)
    val strokeColor = colorResource(R.color.chat_composer_stroke)
    val shape = RoundedCornerShape(15.dp)
    val interactionSource = remember { MutableInteractionSource() }

    Box(
        modifier = modifier
            .height(30.dp)
            .clip(shape)
            .background(containerColor, shape)
            .border(1.dp, strokeColor, shape)
            .clickable(
                interactionSource = interactionSource,
                indication = ripple(
                    color = contentColor.copy(alpha = 0.12f),
                    bounded = true,
                ),
                role = Role.Button,
                onClick = onClick,
            )
            .padding(horizontal = 10.dp),
        contentAlignment = Alignment.Center,
    ) {
        Text(
            text = text,
            color = contentColor,
            fontSize = 11.sp,
            fontWeight = FontWeight.Medium,
            letterSpacing = 0.1.sp,
        )
    }
}

@Composable
private fun ImageAttachmentChip(
    title: String,
    meta: String,
    thumbnail: Bitmap?,
    loading: Boolean,
    onRemove: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val containerColor = colorResource(R.color.chat_composer_bg)
    val strokeColor = colorResource(R.color.chat_composer_stroke)
    val contentColor = colorResource(R.color.chat_text_primary)
    val secondaryColor = colorResource(R.color.chat_text_secondary)
    val thumbBg = colorResource(R.color.chat_user_bubble)
    val imageDescription = stringResource(R.string.image_desc)
    val safeThumbnail = thumbnail?.takeIf { !it.isRecycled }
    val imageBitmap = remember(safeThumbnail) { safeThumbnail?.asImageBitmap() }
    val shape = RoundedCornerShape(14.dp)

    Row(
        modifier = modifier
            .background(containerColor, shape)
            .border(1.dp, strokeColor, shape)
            .padding(start = 8.dp, top = 6.dp, end = 6.dp, bottom = 6.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Box(
            modifier = Modifier
                .size(48.dp)
                .clip(RoundedCornerShape(10.dp))
                .background(thumbBg)
                .semantics { contentDescription = imageDescription },
            contentAlignment = Alignment.Center,
        ) {
            if (!loading && imageBitmap != null) {
                Image(
                    bitmap = imageBitmap,
                    contentDescription = null,
                    modifier = Modifier.fillMaxSize(),
                    contentScale = ContentScale.Crop,
                )
            }
            if (loading) {
                CircularProgressIndicator(
                    modifier = Modifier.size(20.dp),
                    color = contentColor,
                    strokeWidth = 2.dp,
                    trackColor = Color.Transparent,
                )
            }
        }
        Spacer(Modifier.width(10.dp))
        Column(modifier = Modifier.weight(1f)) {
            Text(
                text = title,
                color = contentColor,
                fontSize = 13.sp,
                fontWeight = FontWeight.Bold,
                maxLines = 1,
                overflow = TextOverflow.MiddleEllipsis,
                modifier = Modifier.fillMaxWidth(),
            )
            Text(
                text = meta,
                color = secondaryColor,
                fontSize = 11.sp,
                maxLines = 2,
                overflow = TextOverflow.Ellipsis,
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(top = 2.dp),
            )
        }
        Spacer(Modifier.width(4.dp))
        InputIconButton(
            iconRes = R.drawable.ic_close,
            contentDescriptionRes = R.string.image_attachment_remove,
            tint = secondaryColor,
            width = 32.dp,
            height = 32.dp,
            enabled = true,
            alpha = 1f,
            onClick = onRemove,
        )
    }
}

@Composable
private fun InputTextField(
    state: HomeInputFieldUiState,
    callbacks: HomeInputBarCallbacks,
    focusRequester: FocusRequester,
    modifier: Modifier = Modifier,
) {
    val textPrimary = colorResource(R.color.chat_text_primary)
    val hintColor = colorResource(R.color.chat_text_tertiary)
    val primary = colorResource(R.color.primary)
    val hint = stringResource(state.hintRes)
    val textColor = if (state.enabled) textPrimary else hintColor
    val selectionColors = remember(primary) {
        TextSelectionColors(
            handleColor = primary,
            backgroundColor = primary.copy(alpha = 0.4f),
        )
    }
    val interactionSource = remember { MutableInteractionSource() }

    CompositionLocalProvider(LocalTextSelectionColors provides selectionColors) {
        BasicTextField(
            value = state.value,
            onValueChange = callbacks.onInputValueChange,
            enabled = state.enabled,
            modifier = modifier
                .homeResourceId("et_input")
                .heightIn(min = 48.dp)
                .padding(horizontal = 12.dp, vertical = 12.dp)
                .focusRequester(focusRequester)
                .onFocusChanged { callbacks.onInputFocusChanged(it.isFocused) }
                .semantics { contentDescription = hint },
            textStyle = TextStyle(
                color = textColor,
                fontSize = 15.5.sp,
            ),
            keyboardOptions = KeyboardOptions(
                capitalization = KeyboardCapitalization.Sentences,
                keyboardType = KeyboardType.Text,
            ),
            singleLine = false,
            maxLines = 4,
            interactionSource = interactionSource,
            cursorBrush = SolidColor(if (state.enabled) textPrimary else Color.Transparent),
            decorationBox = { innerTextField ->
                Box(
                    modifier = Modifier.fillMaxWidth(),
                    contentAlignment = Alignment.TopStart,
                ) {
                    if (state.value.text.isEmpty()) {
                        Text(
                            text = hint,
                            color = hintColor,
                            fontSize = 15.5.sp,
                        )
                    }
                    innerTextField()
                }
            },
        )
    }
}

@Composable
private fun HoldToTalkHud(
    state: HomeHoldToTalkHudUiState,
    holdToTalkLevel: State<Float>,
    modifier: Modifier = Modifier,
) {
    val level by holdToTalkLevel
    val onSurface = colorResource(R.color.chat_text_primary)
    val error = colorResource(R.color.error)
    val outline = colorResource(R.color.chat_composer_stroke)
    val surface = colorResource(R.color.chat_composer_bg)
    val maxSeconds = OmniVoiceSession.MAX_RECORD_SECONDS.toLong()
    val elapsedSeconds by produceState(
        initialValue = if (state.capped) maxSeconds else 0L,
        state.startedAtElapsedRealtime,
        state.capped,
    ) {
        if (state.capped) {
            value = maxSeconds
        } else {
            while (true) {
                val elapsed = ((SystemClock.elapsedRealtime() - state.startedAtElapsedRealtime) / 1000L)
                    .coerceIn(0L, maxSeconds)
                value = elapsed
                delay(200)
            }
        }
    }
    val timerText = remember(elapsedSeconds) { DateUtils.formatElapsedTime(elapsedSeconds) }
    val hintRes = when {
        state.cancelling -> R.string.omni_voice_hud_cancel
        state.capped -> R.string.omni_voice_hud_limit
        else -> R.string.omni_voice_hud_send
    }
    Surface(
        modifier = modifier,
        shape = RoundedCornerShape(18.dp),
        color = surface,
        border = BorderStroke(1.dp, outline),
        shadowElevation = 4.dp,
    ) {
        Column(
            modifier = Modifier.padding(horizontal = 16.dp, vertical = 10.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
        ) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                key(state.startedAtElapsedRealtime, state.capped) {
                    AndroidView(
                        factory = { context ->
                            HoldToTalkLevelView(context).apply {
                                importantForAccessibility = View.IMPORTANT_FOR_ACCESSIBILITY_NO
                            }
                        },
                        update = { view ->
                            view.setCanceling(state.cancelling)
                            view.updateLevel(level)
                        },
                        modifier = Modifier
                            .width(42.dp)
                            .height(22.dp),
                    )
                }
                Spacer(Modifier.width(10.dp))
                Text(
                    text = timerText,
                    color = onSurface,
                    fontSize = 16.sp,
                    fontFamily = FontFamily.Monospace,
                )
            }
            Text(
                text = stringResource(hintRes),
                modifier = Modifier
                    .padding(top = 4.dp)
                    .semantics { liveRegion = LiveRegionMode.Polite },
                color = if (state.cancelling) error else onSurface,
                fontSize = 13.sp,
                textAlign = TextAlign.Center,
            )
        }
    }
}

internal class HoldToTalkGesture {
    private var submit = false
    val cancelled: Boolean get() = !submit

    /** Returns true when a pointer event ends the gesture. */
    fun onPointer(
        pressed: Boolean?,
        consumed: Boolean,
        secondaryPointerDown: Boolean,
        pastThreshold: Boolean,
    ): Boolean {
        if (pressed == null || consumed || secondaryPointerDown) return true
        if (pressed) return false
        submit = !pastThreshold
        return true
    }
}

@Composable
private fun HoldToTalkButton(
    state: HomeHoldToTalkUiState,
    callbacks: HomeInputBarCallbacks,
    modifier: Modifier = Modifier,
) {
    val onSurface = colorResource(R.color.chat_text_primary)
    val labelRes = when (state.status) {
        HomeHoldToTalkStatus.HOLD -> R.string.omni_wechat_hold
        HomeHoldToTalkStatus.RELEASE_TO_SEND,
        HomeHoldToTalkStatus.RELEASE_TO_CANCEL,
        -> R.string.omni_voice_recording
        HomeHoldToTalkStatus.PROCESSING -> R.string.omni_voice_processing
    }
    val label = stringResource(labelRes)
    val accessibleHoldLabel = stringResource(R.string.omni_wechat_accessible_hold)
    val interactionSource = remember { MutableInteractionSource() }
    val currentCallbacks by rememberUpdatedState(callbacks)
    val currentEnabled by rememberUpdatedState(state.enabled)

    Box(
        modifier = modifier
            .heightIn(min = 48.dp)
            .indication(
                interactionSource = interactionSource,
                indication = ripple(
                    color = onSurface.copy(alpha = 0.12f),
                    bounded = true,
                ),
            )
            .pointerInput(Unit) {
                val cancelThresholdPx = 80.dp.toPx()
                awaitEachGesture {
                    val down = awaitFirstDown()
                    if (!currentEnabled) return@awaitEachGesture
                    down.consume()
                    val pointerId = down.id
                    val startY = down.position.y
                    val started = currentCallbacks.onHoldToTalkStart()
                    var pressInteraction: PressInteraction.Press? = null
                    if (started) {
                        val press = PressInteraction.Press(down.position)
                        interactionSource.tryEmit(press)
                        pressInteraction = press
                    }
                    var slideCancelled = false
                    val gesture = HoldToTalkGesture()
                    try {
                        while (true) {
                            val event = awaitPointerEvent()
                            val change = event.changes.firstOrNull { it.id == pointerId }
                            val secondaryPointerDown = event.changes.any {
                                it.id != pointerId && it.pressed
                            }
                            val pastThreshold = change != null &&
                                startY - change.position.y >= cancelThresholdPx
                            val ended = gesture.onPointer(
                                pressed = change?.pressed,
                                consumed = change?.isConsumed == true,
                                secondaryPointerDown = secondaryPointerDown,
                                pastThreshold = pastThreshold,
                            )
                            if (change != null && !change.isConsumed) change.consume()
                            if (ended) break
                            if (started && pastThreshold != slideCancelled) {
                                slideCancelled = pastThreshold
                                currentCallbacks.onHoldToTalkCancelChanged(slideCancelled)
                                if (slideCancelled) {
                                    pressInteraction?.let { press ->
                                        interactionSource.tryEmit(PressInteraction.Cancel(press))
                                    }
                                    pressInteraction = null
                                } else {
                                    val press = PressInteraction.Press(requireNotNull(change).position)
                                    interactionSource.tryEmit(press)
                                    pressInteraction = press
                                }
                            }
                        }
                    } finally {
                        pressInteraction?.let { press ->
                            val interaction = if (gesture.cancelled) {
                                PressInteraction.Cancel(press)
                            } else {
                                PressInteraction.Release(press)
                            }
                            interactionSource.tryEmit(interaction)
                        }
                        currentCallbacks.onHoldToTalkEnd(gesture.cancelled)
                    }
                }
            }
            .onKeyEvent { event ->
                if (!currentEnabled) {
                    false
                } else if (
                    event.type == KeyEventType.KeyUp &&
                    (
                        event.key == Key.Enter ||
                            event.key == Key.NumPadEnter ||
                            event.key == Key.Spacebar ||
                            event.key == Key.DirectionCenter
                        )
                ) {
                    currentCallbacks.onHoldToTalkClick()
                    true
                } else {
                    false
                }
            }
            .focusable(
                enabled = state.enabled,
                interactionSource = interactionSource,
            )
            .semantics(mergeDescendants = true) {
                role = Role.Button
                liveRegion = LiveRegionMode.Polite
                if (!currentEnabled) disabled()
                onClick(label = accessibleHoldLabel) {
                    if (currentEnabled) {
                        currentCallbacks.onHoldToTalkClick()
                        true
                    } else {
                        false
                    }
                }
            },
        contentAlignment = Alignment.Center,
    ) {
        Text(
            text = label,
            color = onSurface,
            fontSize = 16.sp,
            fontWeight = FontWeight.Bold,
            letterSpacing = 0.5.sp,
            textAlign = TextAlign.Center,
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 8.dp),
        )
    }
}

@Composable
private fun ButtonStateIcon(
    state: HomeInputIconButtonUiState,
    iconRes: Int,
    contentDescriptionRes: Int,
    tint: Color,
    width: Dp,
    height: Dp,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
    endMargin: Dp = 0.dp,
) {
    if (!state.visible) return
    InputIconButton(
        iconRes = iconRes,
        contentDescriptionRes = contentDescriptionRes,
        tint = tint,
        width = width,
        height = height,
        enabled = state.enabled,
        alpha = state.alpha,
        onClick = onClick,
        modifier = modifier,
    )
    if (endMargin != 0.dp) {
        Spacer(Modifier.width(endMargin))
    }
}

@Composable
private fun InputIconButton(
    iconRes: Int,
    contentDescriptionRes: Int,
    tint: Color,
    width: Dp,
    height: Dp,
    enabled: Boolean,
    alpha: Float,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val rippleColor = colorResource(R.color.chat_text_primary).copy(alpha = 0.12f)
    val description = stringResource(contentDescriptionRes)
    val interactionSource = remember { MutableInteractionSource() }

    Box(
        modifier = modifier
            .size(width = width, height = height)
            .alpha(alpha)
            .clickable(
                interactionSource = interactionSource,
                indication = ripple(
                    color = rippleColor,
                    bounded = false,
                ),
                enabled = enabled,
                role = Role.Button,
                onClick = onClick,
            )
            .semantics { contentDescription = description },
        contentAlignment = Alignment.Center,
    ) {
        Image(
            painter = painterResource(iconRes),
            contentDescription = null,
            modifier = Modifier.size(24.dp),
            colorFilter = ColorFilter.tint(tint),
        )
    }
}
