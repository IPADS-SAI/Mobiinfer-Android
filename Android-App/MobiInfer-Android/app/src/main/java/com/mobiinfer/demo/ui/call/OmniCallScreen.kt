package com.mobiinfer.demo.ui.call

import android.view.TextureView
import android.view.ViewGroup
import androidx.annotation.DrawableRes
import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.core.FastOutSlowInEasing
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.Spring
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.spring
import androidx.compose.animation.core.tween
import androidx.compose.animation.expandVertically
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.scaleIn
import androidx.compose.animation.scaleOut
import androidx.compose.animation.shrinkVertically
import androidx.compose.animation.slideInVertically
import androidx.compose.animation.slideOutVertically
import androidx.compose.animation.togetherWith
import androidx.compose.foundation.ExperimentalFoundationApi
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.combinedClickable
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.interaction.collectIsPressedAsState
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.displayCutout
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.systemBars
import androidx.compose.foundation.layout.union
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.layout.windowInsetsPadding
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.rotate
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Shadow
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.liveRegion
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.semantics.LiveRegionMode
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import com.mobiinfer.demo.R
import com.mobiinfer.demo.ui.theme.MobiPlaybackColors
import com.mobiinfer.demo.ui.theme.MobiShapes
import com.mobiinfer.demo.ui.theme.MobiTheme

private val CallCanvasDark = Color(0xFF07090E)
private val CallSurfaceGlass = Color(0x66090C14)
private val CallPopoverGlass = Color(0xEE10141F)
private val CallHairline = Color.White.copy(alpha = 0.12f)
private val CallButtonFrosted = Color.White.copy(alpha = 0.16f)
private val CallButtonActiveBg = Color.White
private val CallButtonActiveInk = Color(0xFF12151C)
private val CallHangupCrimson = Color(0xFFE53935)

@OptIn(ExperimentalFoundationApi::class)
@Composable
internal fun OmniCallScreen(
    state: OmniCallUiState,
    audioProvider: () -> OmniCallAudioTelemetry,
    previewView: TextureView,
    actions: OmniCallActions,
) {
    val haptic = LocalHapticFeedback.current
    var immersiveVideoChromeHidden by remember { mutableStateOf(false) }

    val safeInsets = WindowInsets.systemBars.union(WindowInsets.displayCutout)
    val cameraAlpha by animateFloatAsState(
        targetValue = if (state.cameraActive) 1f else 0f,
        animationSpec = tween(durationMillis = 320, easing = FastOutSlowInEasing),
        label = "cameraAlpha",
    )
    val showChrome = !state.cameraActive || !immersiveVideoChromeHidden || state.toolsMenuOpen ||
        state.linkPromptOpen || state.fatalErrorMessage != null

    MobiTheme(dark = true) {
        Box(
            modifier = Modifier
                .fillMaxSize()
                .background(CallCanvasDark),
        ) {
            // Layer 1a: Persistent Camera2 TextureView (stays mounted so SurfaceTexture stays valid).
            AndroidView(
                factory = {
                    (previewView.parent as? ViewGroup)?.removeView(previewView)
                    previewView
                },
                modifier = Modifier
                    .fillMaxSize()
                    .graphicsLayer { alpha = cameraAlpha },
            )

            // Layer 1b: Voice-only ambient stage with fluid Voice Orb.
            AnimatedVisibility(
                visible = !state.cameraActive,
                enter = fadeIn(tween(300)) + scaleIn(tween(320), initialScale = 0.96f),
                exit = fadeOut(tween(240)) + scaleOut(tween(240), targetScale = 0.96f),
            ) {
                VoiceStage(
                    state = state,
                    audioProvider = audioProvider,
                )
            }

            // Tap surface: dismiss popover or toggle immersive video chrome.
            Box(
                modifier = Modifier
                    .fillMaxSize()
                    .clickable(
                        interactionSource = remember { MutableInteractionSource() },
                        indication = null,
                    ) {
                        when {
                            state.toolsMenuOpen -> actions.onSetToolsMenuOpen(false)
                            state.cameraActive -> immersiveVideoChromeHidden = !immersiveVideoChromeHidden
                        }
                    },
            )

            // Subtle top & bottom contrast scrims for effortless readability over live camera.
            AnimatedVisibility(
                visible = showChrome || state.subtitleText != null,
                enter = fadeIn(tween(220)),
                exit = fadeOut(tween(220)),
            ) {
                Box(modifier = Modifier.fillMaxSize()) {
                    Box(
                        modifier = Modifier
                            .fillMaxWidth()
                            .height(176.dp)
                            .align(Alignment.TopCenter)
                            .background(
                                Brush.verticalGradient(
                                    colorStops = arrayOf(
                                        0.0f to MobiPlaybackColors.scrim(if (state.cameraActive) 0.62f else 0.36f),
                                        0.55f to MobiPlaybackColors.scrim(if (state.cameraActive) 0.22f else 0.10f),
                                        1.0f to Color.Transparent,
                                    ),
                                ),
                            ),
                    )
                    Box(
                        modifier = Modifier
                            .fillMaxWidth()
                            .height(272.dp)
                            .align(Alignment.BottomCenter)
                            .background(
                                Brush.verticalGradient(
                                    colorStops = arrayOf(
                                        0.0f to Color.Transparent,
                                        0.42f to MobiPlaybackColors.scrim(if (state.cameraActive) 0.32f else 0.18f),
                                        1.0f to MobiPlaybackColors.scrim(if (state.cameraActive) 0.78f else 0.56f),
                                    ),
                                ),
                            ),
                    )
                }
            }

            // Layer 2: Minimal Top Bar + Collapsible Debug HUD + Dynamic-Island Tool Notice.
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .align(Alignment.TopCenter)
                    .windowInsetsPadding(safeInsets)
                    .padding(horizontal = 16.dp, vertical = 10.dp),
            ) {
                AnimatedVisibility(
                    visible = showChrome,
                    enter = fadeIn(tween(200)) + slideInVertically(tween(220)) { -it / 3 },
                    exit = fadeOut(tween(180)) + slideOutVertically(tween(180)) { -it / 3 },
                ) {
                    TopStatusBar(
                        state = state,
                        toolsMenuOpen = state.toolsMenuOpen,
                        onLongPressDebugToggle = {
                            haptic.performHapticFeedback(HapticFeedbackType.LongPress)
                            actions.onToggleDebugHud()
                        },
                        onToggleTorch = {
                            haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                            actions.onToggleTorch()
                        },
                        onToggleToolsMenu = {
                            haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                            actions.onSetToolsMenuOpen(!state.toolsMenuOpen)
                        },
                    )
                }

                // Collapsible engineering Debug HUD (hidden by default).
                AnimatedVisibility(
                    visible = state.debugHudEnabled && showChrome,
                    enter = fadeIn(tween(200)) + expandVertically(tween(240)),
                    exit = fadeOut(tween(160)) + shrinkVertically(tween(200)),
                ) {
                    CallDebugHud(
                        state = state,
                        audioProvider = audioProvider,
                        onClose = actions.onToggleDebugHud,
                        modifier = Modifier.padding(top = 10.dp),
                    )
                }

                // Dynamic-Island style floating tool/status notice.
                AnimatedVisibility(
                    visible = state.toolNotice != null,
                    enter = fadeIn(tween(200)) + slideInVertically(tween(220)) { -it / 2 },
                    exit = fadeOut(tween(180)) + slideOutVertically(tween(180)) { -it / 2 },
                    modifier = Modifier
                        .align(Alignment.CenterHorizontally)
                        .padding(top = 10.dp),
                ) {
                    state.toolNotice?.let { notice ->
                        ToolNoticePill(notice = notice)
                    }
                }
            }

            // Compact Quick Tools Popover (anchored top-right below the + button).
            AnimatedVisibility(
                visible = state.toolsMenuOpen,
                enter = fadeIn(tween(160)) + scaleIn(tween(180), initialScale = 0.92f),
                exit = fadeOut(tween(130)) + scaleOut(tween(140), targetScale = 0.94f),
                modifier = Modifier
                    .align(Alignment.TopEnd)
                    .windowInsetsPadding(safeInsets)
                    .padding(top = 60.dp, end = 16.dp),
            ) {
                QuickToolsPopover(
                    state = state,
                    onNote = {
                        actions.onSetToolsMenuOpen(false)
                        actions.onQuickNote()
                    },
                    onOcr = {
                        actions.onSetToolsMenuOpen(false)
                        actions.onQuickOcr()
                    },
                    onStatus = {
                        actions.onSetToolsMenuOpen(false)
                        actions.onQuickStatus()
                    },
                    onLink = {
                        actions.onSetToolsMenuOpen(false)
                        actions.onSetLinkPromptOpen(true)
                    },
                    onToggleSubtitles = {
                        actions.onToggleSubtitles()
                    },
                    onToggleDebugHud = {
                        actions.onSetToolsMenuOpen(false)
                        actions.onToggleDebugHud()
                    },
                )
            }

            // Layer 3: Lower-third borderless cinema subtitles + minimal floating dock.
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .align(Alignment.BottomCenter)
                    .windowInsetsPadding(safeInsets)
                    .padding(horizontal = 20.dp)
                    .padding(bottom = 22.dp),
                horizontalAlignment = Alignment.CenterHorizontally,
            ) {
                // Borderless cinema subtitles (fade away cleanly when idle).
                val visibleSubtitle = state.subtitleText
                    ?.takeIf { it.isNotBlank() && (state.subtitlesEnabled || state.subtitleIsError) }
                AnimatedVisibility(
                    visible = visibleSubtitle != null,
                    enter = fadeIn(tween(220)),
                    exit = fadeOut(tween(260)),
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(bottom = if (showChrome) 22.dp else 8.dp),
                ) {
                    if (visibleSubtitle != null) {
                        CinemaSubtitleText(
                            text = visibleSubtitle,
                            isSpeaking = state.subtitleIsSpeaking,
                            isError = state.subtitleIsError,
                        )
                    }
                }

                // Minimal floating circular dock.
                AnimatedVisibility(
                    visible = showChrome,
                    enter = fadeIn(tween(200)) + slideInVertically(tween(240)) { it / 3 },
                    exit = fadeOut(tween(180)) + slideOutVertically(tween(180)) { it / 3 },
                ) {
                    CallControlDock(
                        state = state,
                        onToggleMute = {
                            haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                            actions.onToggleMute()
                        },
                        onToggleCamera = {
                            haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                            actions.onToggleCamera()
                        },
                        onFlipCamera = {
                            haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                            actions.onFlipCamera()
                        },
                        onHangup = {
                            haptic.performHapticFeedback(HapticFeedbackType.LongPress)
                            actions.onHangup()
                        },
                    )
                }
            }

            // Dark-themed inline link URL prompt overlay.
            AnimatedVisibility(
                visible = state.linkPromptOpen,
                enter = fadeIn(tween(180)),
                exit = fadeOut(tween(150)),
            ) {
                LinkPromptOverlay(
                    onDismiss = { actions.onSetLinkPromptOpen(false) },
                    onSubmit = { url ->
                        actions.onSetLinkPromptOpen(false)
                        actions.onSubmitLink(url)
                    },
                )
            }

            // Dark-themed fatal error overlay.
            AnimatedVisibility(
                visible = state.fatalErrorMessage != null,
                enter = fadeIn(tween(200)),
                exit = fadeOut(tween(160)),
            ) {
                state.fatalErrorMessage?.let { message ->
                    FatalErrorOverlay(
                        message = message,
                        onRetry = actions.onRetryFatalError,
                        onEnd = actions.onHangup,
                    )
                }
            }
        }
    }
}

@Composable
private fun VoiceStage(
    state: OmniCallUiState,
    audioProvider: () -> OmniCallAudioTelemetry,
) {
    val phaseText = when (state.phase) {
        OmniCallPhase.CONNECTING -> stringResource(R.string.omni_call_phase_connecting)
        OmniCallPhase.UPGRADING_VISION -> stringResource(R.string.omni_call_phase_starting_vision)
        OmniCallPhase.LISTENING -> stringResource(R.string.omni_call_phase_listening)
        OmniCallPhase.AI_SPEAKING -> stringResource(R.string.omni_call_phase_speaking)
        OmniCallPhase.BARGE_IN -> stringResource(R.string.omni_call_phase_interrupted)
        OmniCallPhase.MUTED -> stringResource(R.string.omni_call_phase_muted)
        OmniCallPhase.ERROR -> stringResource(R.string.omni_vc_connect_failed)
    }

    val orbPhysics = rememberOrbPhysics(state.phase, audioProvider)
    Box(modifier = Modifier.fillMaxSize()) {
        VoiceAmbientBackdrop(
            phase = state.phase,
            physics = orbPhysics,
        )

        Column(
            modifier = Modifier
                .align(Alignment.Center)
                .padding(horizontal = 32.dp)
                .padding(bottom = 44.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
        ) {
            VoiceOrb(
                physics = orbPhysics,
                size = 264.dp,
            )

            Spacer(Modifier.height(6.dp))

            if (state.modelTitle.isNotBlank()) {
                Text(
                    text = state.modelTitle,
                    color = Color.White.copy(alpha = 0.90f),
                    fontSize = 16.sp,
                    fontWeight = FontWeight.Medium,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                    textAlign = TextAlign.Center,
                )
                Spacer(Modifier.height(6.dp))
            }

            AnimatedContent(
                targetState = phaseText,
                transitionSpec = { fadeIn(tween(180)) togetherWith fadeOut(tween(140)) },
                label = "phaseCaption",
            ) { caption ->
                Text(
                    text = caption,
                    color = when (state.phase) {
                        OmniCallPhase.BARGE_IN -> Color(0xFFFCD34D)
                        OmniCallPhase.MUTED -> Color.White.copy(alpha = 0.48f)
                        OmniCallPhase.AI_SPEAKING -> Color(0xFFBFDBFE)
                        else -> Color.White.copy(alpha = 0.62f)
                    },
                    fontSize = 13.sp,
                    fontWeight = FontWeight.Normal,
                    textAlign = TextAlign.Center,
                    modifier = Modifier.semantics { liveRegion = LiveRegionMode.Polite },
                )
            }
        }
    }
}

@OptIn(ExperimentalFoundationApi::class)
@Composable
private fun TopStatusBar(
    state: OmniCallUiState,
    toolsMenuOpen: Boolean,
    onLongPressDebugToggle: () -> Unit,
    onToggleTorch: () -> Unit,
    onToggleToolsMenu: () -> Unit,
) {
    val modeTitle = when (state.mode) {
        OmniCallMode.SCREEN_SHARE -> stringResource(R.string.omni_screen_share_active)
        OmniCallMode.VIDEO -> stringResource(R.string.omni_call_title_video)
        OmniCallMode.VOICE -> stringResource(R.string.omni_call_title_voice)
    }

    val pulse = rememberInfiniteTransition(label = "statusDotPulse")
    val dotAlpha by pulse.animateFloat(
        initialValue = 0.45f,
        targetValue = 1.0f,
        animationSpec = infiniteRepeatable(
            animation = tween(durationMillis = 1200, easing = FastOutSlowInEasing),
            repeatMode = RepeatMode.Reverse,
        ),
        label = "dotAlpha",
    )

    val dotColor = when {
        state.fatalErrorMessage != null -> Color(0xFFEF4444)
        !state.connected -> Color(0xFFF59E0B)
        state.micMuted -> Color(0xFF94A3B8)
        state.phase == OmniCallPhase.AI_SPEAKING -> Color(0xFF60A5FA)
        else -> Color(0xFF34D399)
    }

    val plusRotation by animateFloatAsState(
        targetValue = if (toolsMenuOpen) 45f else 0f,
        animationSpec = spring(stiffness = Spring.StiffnessMediumLow),
        label = "toolsIconRotation",
    )

    Row(
        modifier = Modifier
            .fillMaxWidth()
            .height(44.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.SpaceBetween,
    ) {
        // Left minimal status pill (long-press toggles Debug HUD).
        Row(
            modifier = Modifier
                .height(36.dp)
                .clip(CircleShape)
                .background(CallSurfaceGlass)
                .border(0.75.dp, CallHairline, CircleShape)
                .combinedClickable(
                    onClick = {},
                    onLongClick = onLongPressDebugToggle,
                    onLongClickLabel = stringResource(R.string.omni_call_debug_hud_label),
                )
                .padding(horizontal = 12.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Box(
                modifier = Modifier
                    .size(7.dp)
                    .alpha(if (state.connected && !state.micMuted) 1f else dotAlpha)
                    .clip(CircleShape)
                    .background(dotColor),
            )
            Spacer(Modifier.width(7.dp))
            Text(
                text = modeTitle,
                color = Color.White.copy(alpha = 0.92f),
                fontSize = 12.5.sp,
                fontWeight = FontWeight.Medium,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
            )
            Spacer(Modifier.width(7.dp))
            Text(
                text = state.elapsedText,
                color = Color.White.copy(alpha = 0.64f),
                style = TextStyle(
                    fontSize = 12.sp,
                    fontWeight = FontWeight.Medium,
                    fontFeatureSettings = "tnum",
                ),
                maxLines = 1,
            )
            if (state.debugHudEnabled) {
                Spacer(Modifier.width(6.dp))
                Box(
                    modifier = Modifier
                        .size(5.dp)
                        .clip(CircleShape)
                        .background(Color(0xFFF59E0B)),
                )
            }
        }

        // Right compact utility icons (optional torch + quick tools + button).
        Row(
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            if (shouldShowCallTorchButton(state)) {
                TopIconCircleButton(
                    iconRes = if (state.torchEnabled) R.drawable.ic_flashlight_off
                    else R.drawable.ic_flashlight_on,
                    contentDescription = stringResource(
                        if (state.torchEnabled) R.string.duplex_hardware_turn_flashlight_off
                        else R.string.duplex_hardware_turn_flashlight_on,
                    ),
                    active = state.torchEnabled,
                    onClick = onToggleTorch,
                )
            }

            TopIconCircleButton(
                iconRes = R.drawable.ic_add,
                contentDescription = stringResource(
                    if (toolsMenuOpen) R.string.omni_call_tools_close
                    else R.string.omni_call_tools_open,
                ),
                active = toolsMenuOpen,
                iconRotation = plusRotation,
                onClick = onToggleToolsMenu,
            )
        }
    }
}

@Composable
private fun TopIconCircleButton(
    @DrawableRes iconRes: Int,
    contentDescription: String,
    active: Boolean,
    iconRotation: Float = 0f,
    onClick: () -> Unit,
) {
    val bg = if (active) CallButtonActiveBg else CallSurfaceGlass
    val tint = if (active) CallButtonActiveInk else Color.White.copy(alpha = 0.92f)
    Box(
        modifier = Modifier
            .size(38.dp)
            .clip(CircleShape)
            .background(bg)
            .border(0.75.dp, if (active) Color.Transparent else CallHairline, CircleShape)
            .clickable(
                role = Role.Button,
                onClickLabel = contentDescription,
                onClick = onClick,
            ),
        contentAlignment = Alignment.Center,
    ) {
        Icon(
            painter = painterResource(iconRes),
            contentDescription = contentDescription,
            tint = tint,
            modifier = Modifier
                .size(18.dp)
                .rotate(iconRotation),
        )
    }
}

@Composable
private fun QuickToolsPopover(
    state: OmniCallUiState,
    onNote: () -> Unit,
    onOcr: () -> Unit,
    onStatus: () -> Unit,
    onLink: () -> Unit,
    onToggleSubtitles: () -> Unit,
    onToggleDebugHud: () -> Unit,
) {
    val shape = MobiShapes.Medium
    val toolsEnabled = state.connected
    val showOcr = state.cameraActive && state.visionLoaded

    Column(
        modifier = Modifier
            .widthIn(min = 196.dp, max = 236.dp)
            .background(CallPopoverGlass, shape)
            .border(0.75.dp, Color.White.copy(alpha = 0.14f), shape)
            .padding(vertical = 6.dp),
    ) {
        QuickToolRow(
            iconRes = R.drawable.ic_vc_note,
            label = stringResource(
                if (state.cameraActive || state.mode == OmniCallMode.SCREEN_SHARE) R.string.omni_vc_chip_note
                else R.string.omni_vc_chip_note_voice,
            ),
            enabled = toolsEnabled,
            onClick = onNote,
        )
        if (showOcr) {
            QuickToolRow(
                iconRes = R.drawable.ic_vc_copy,
                label = stringResource(R.string.omni_vc_chip_ocr),
                enabled = toolsEnabled,
                onClick = onOcr,
            )
        }
        QuickToolRow(
            iconRes = R.drawable.ic_vc_status,
            label = stringResource(R.string.omni_vc_chip_status),
            enabled = toolsEnabled,
            onClick = onStatus,
        )
        QuickToolRow(
            iconRes = R.drawable.ic_vc_link,
            label = stringResource(R.string.omni_vc_fetch_link),
            enabled = toolsEnabled,
            onClick = onLink,
        )

        Box(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 14.dp, vertical = 4.dp)
                .height(0.75.dp)
                .background(Color.White.copy(alpha = 0.10f)),
        )

        QuickToggleRow(
            label = stringResource(R.string.omni_call_subtitles_label),
            checked = state.subtitlesEnabled,
            onClick = onToggleSubtitles,
        )
        QuickToggleRow(
            label = stringResource(R.string.omni_call_debug_hud_label),
            checked = state.debugHudEnabled,
            onClick = onToggleDebugHud,
        )
    }
}

@Composable
private fun QuickToolRow(
    @DrawableRes iconRes: Int,
    label: String,
    enabled: Boolean,
    onClick: () -> Unit,
) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .height(44.dp)
            .alpha(if (enabled) 1f else 0.42f)
            .clickable(enabled = enabled, role = Role.Button, onClick = onClick)
            .padding(horizontal = 14.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Icon(
            painter = painterResource(iconRes),
            contentDescription = null,
            tint = Color.White.copy(alpha = 0.86f),
            modifier = Modifier.size(17.dp),
        )
        Spacer(Modifier.width(10.dp))
        Text(
            text = label,
            color = Color.White.copy(alpha = 0.92f),
            fontSize = 13.5.sp,
            fontWeight = FontWeight.Normal,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
        )
    }
}

@Composable
private fun QuickToggleRow(
    label: String,
    checked: Boolean,
    onClick: () -> Unit,
) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .height(40.dp)
            .clickable(role = Role.Switch, onClick = onClick)
            .padding(horizontal = 14.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.SpaceBetween,
    ) {
        Text(
            text = label,
            color = Color.White.copy(alpha = 0.78f),
            fontSize = 13.sp,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
        )
        Box(
            modifier = Modifier
                .size(width = 30.dp, height = 18.dp)
                .clip(CircleShape)
                .background(if (checked) Color(0xFF34D399) else Color.White.copy(alpha = 0.18f))
                .padding(2.dp),
            contentAlignment = if (checked) Alignment.CenterEnd else Alignment.CenterStart,
        ) {
            Box(
                modifier = Modifier
                    .size(14.dp)
                    .clip(CircleShape)
                    .background(Color.White),
            )
        }
    }
}

@Composable
private fun ToolNoticePill(notice: OmniToolNotice) {
    val accent = when (notice.kind) {
        OmniToolNoticeKind.RUNNING -> Color(0xFFFDE68A)
        OmniToolNoticeKind.SUCCESS -> Color(0xFF6EE7B7)
        OmniToolNoticeKind.WARNING -> Color(0xFFFCD34D)
        OmniToolNoticeKind.INFO -> Color(0xFFE2E8F0)
    }
    val iconRes = when (notice.kind) {
        OmniToolNoticeKind.RUNNING -> R.drawable.ic_vc_running
        OmniToolNoticeKind.SUCCESS -> R.drawable.ic_vc_check
        OmniToolNoticeKind.WARNING -> R.drawable.ic_vc_bolt
        OmniToolNoticeKind.INFO -> R.drawable.ic_vc_duplex_arrows
    }

    Row(
        modifier = Modifier
            .widthIn(max = 312.dp)
            .clip(MobiShapes.Large)
            .background(Color(0xDE0E121B))
            .border(0.75.dp, Color.White.copy(alpha = 0.14f), MobiShapes.Large)
            .padding(horizontal = 14.dp, vertical = 8.dp)
            .semantics { liveRegion = LiveRegionMode.Polite },
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Icon(
            painter = painterResource(iconRes),
            contentDescription = null,
            tint = accent,
            modifier = Modifier.size(14.dp),
        )
        Spacer(Modifier.width(8.dp))
        Text(
            text = notice.text,
            color = accent,
            fontSize = 12.5.sp,
            lineHeight = 17.sp,
            fontWeight = FontWeight.Medium,
            maxLines = 3,
            overflow = TextOverflow.Ellipsis,
        )
    }
}

@Composable
private fun CinemaSubtitleText(
    text: String,
    isSpeaking: Boolean,
    isError: Boolean,
) {
    val inkColor = when {
        isError -> Color(0xFFFCD34D)
        isSpeaking -> Color.White.copy(alpha = 0.96f)
        else -> Color.White.copy(alpha = 0.72f)
    }
    Text(
        text = text,
        color = inkColor,
        style = TextStyle(
            fontSize = 15.5.sp,
            lineHeight = 22.5.sp,
            fontWeight = FontWeight.Normal,
            textAlign = TextAlign.Center,
            shadow = Shadow(
                color = Color.Black.copy(alpha = 0.72f),
                offset = Offset(0f, 1.5f),
                blurRadius = 10f,
            ),
        ),
        maxLines = 3,
        overflow = TextOverflow.Ellipsis,
        modifier = Modifier
            .fillMaxWidth()
            .padding(horizontal = 8.dp)
            .semantics { liveRegion = LiveRegionMode.Polite },
    )
}

@Composable
private fun CallControlDock(
    state: OmniCallUiState,
    onToggleMute: () -> Unit,
    onToggleCamera: () -> Unit,
    onFlipCamera: () -> Unit,
    onHangup: () -> Unit,
) {
    val showCameraButton = state.cameraToggleVisible
    val showFlipButton = state.cameraActive

    Row(
        horizontalArrangement = Arrangement.spacedBy(18.dp, Alignment.CenterHorizontally),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        // 1. Mute / Unmute
        DockCircleButton(
            iconRes = if (state.micMuted) R.drawable.ic_mic_off else R.drawable.ic_mic,
            contentDescription = stringResource(
                if (state.micMuted) R.string.omni_vc_btn_unmute else R.string.omni_vc_btn_mute,
            ),
            active = state.micMuted,
            enabled = state.connected,
            onClick = onToggleMute,
        )

        // 2. Toggle Camera (hidden in screen share mode)
        if (showCameraButton) {
            DockCircleButton(
                iconRes = if (state.cameraActive) R.drawable.ic_videocam else R.drawable.ic_videocam_off,
                contentDescription = stringResource(
                    if (state.cameraActive) R.string.omni_vc_btn_camera_off
                    else R.string.omni_vc_btn_camera_on,
                ),
                active = state.cameraActive,
                enabled = state.cameraToggleEnabled,
                loading = state.visionUpgrading,
                onClick = onToggleCamera,
            )
        }

        // 3. Flip Camera (shown only when camera is active)
        if (showFlipButton) {
            DockCircleButton(
                iconRes = R.drawable.ic_flip_camera,
                contentDescription = stringResource(R.string.omni_vc_btn_flip),
                active = false,
                enabled = state.connected && state.canFlipCamera,
                onClick = onFlipCamera,
            )
        }

        // 4. Hang Up (primary crimson pill with elevated visual weight)
        DockHangupButton(
            contentDescription = stringResource(R.string.omni_vc_btn_hangup),
            onClick = onHangup,
        )
    }
}

@Composable
private fun DockCircleButton(
    @DrawableRes iconRes: Int,
    contentDescription: String,
    active: Boolean,
    enabled: Boolean,
    loading: Boolean = false,
    size: Dp = 58.dp,
    onClick: () -> Unit,
) {
    val interactionSource = remember { MutableInteractionSource() }
    val pressed by interactionSource.collectIsPressedAsState()
    val scale by animateFloatAsState(
        targetValue = if (pressed && enabled) 0.91f else 1f,
        animationSpec = spring(stiffness = Spring.StiffnessMedium),
        label = "dockBtnScale",
    )

    val bgColor = if (active) CallButtonActiveBg else CallButtonFrosted
    val iconTint = if (active) CallButtonActiveInk else Color.White

    Box(
        modifier = Modifier
            .size(size)
            .graphicsLayer {
                scaleX = scale
                scaleY = scale
                alpha = if (enabled || loading) 1f else 0.42f
            }
            .clip(CircleShape)
            .background(bgColor)
            .border(
                width = 0.75.dp,
                color = if (active) Color.Transparent else Color.White.copy(alpha = 0.14f),
                shape = CircleShape,
            )
            .clickable(
                interactionSource = interactionSource,
                indication = null,
                enabled = enabled,
                role = Role.Button,
                onClickLabel = contentDescription,
                onClick = onClick,
            )
            .semantics { this.contentDescription = contentDescription },
        contentAlignment = Alignment.Center,
    ) {
        if (loading) {
            CircularProgressIndicator(
                modifier = Modifier.size(22.dp),
                color = iconTint,
                strokeWidth = 2.dp,
            )
        } else {
            Icon(
                painter = painterResource(iconRes),
                contentDescription = null,
                tint = iconTint,
                modifier = Modifier.size(24.dp),
            )
        }
    }
}

@Composable
private fun DockHangupButton(
    contentDescription: String,
    onClick: () -> Unit,
) {
    val interactionSource = remember { MutableInteractionSource() }
    val pressed by interactionSource.collectIsPressedAsState()
    val scale by animateFloatAsState(
        targetValue = if (pressed) 0.91f else 1f,
        animationSpec = spring(stiffness = Spring.StiffnessMedium),
        label = "hangupScale",
    )

    Box(
        modifier = Modifier
            .size(width = 72.dp, height = 58.dp)
            .graphicsLayer {
                scaleX = scale
                scaleY = scale
            }
            .clip(CircleShape)
            .background(CallHangupCrimson)
            .clickable(
                interactionSource = interactionSource,
                indication = null,
                role = Role.Button,
                onClickLabel = contentDescription,
                onClick = onClick,
            )
            .semantics { this.contentDescription = contentDescription },
        contentAlignment = Alignment.Center,
    ) {
        Icon(
            painter = painterResource(R.drawable.ic_call_end),
            contentDescription = null,
            tint = Color.White,
            modifier = Modifier.size(25.dp),
        )
    }
}

@Composable
private fun LinkPromptOverlay(
    onDismiss: () -> Unit,
    onSubmit: (String) -> Unit,
) {
    var url by remember { mutableStateOf("") }
    val shape = MobiShapes.Card

    Box(
        modifier = Modifier
            .fillMaxSize()
            .background(Color.Black.copy(alpha = 0.56f))
            .imePadding()
            .clickable(
                interactionSource = remember { MutableInteractionSource() },
                indication = null,
                onClick = onDismiss,
            )
            .padding(horizontal = 24.dp),
        contentAlignment = Alignment.Center,
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .widthIn(max = 360.dp)
                .background(CallPopoverGlass, shape)
                .border(0.75.dp, Color.White.copy(alpha = 0.14f), shape)
                .clickable(
                    interactionSource = remember { MutableInteractionSource() },
                    indication = null,
                    onClick = {},
                )
                .padding(20.dp),
        ) {
            Text(
                text = stringResource(R.string.omni_vc_fetch_link),
                color = Color.White,
                fontSize = 16.sp,
                fontWeight = FontWeight.Medium,
            )
            Spacer(Modifier.height(14.dp))
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .background(Color.White.copy(alpha = 0.08f), MobiShapes.Small)
                    .border(0.75.dp, Color.White.copy(alpha = 0.14f), MobiShapes.Small)
                    .padding(horizontal = 14.dp, vertical = 12.dp),
            ) {
                if (url.isEmpty()) {
                    Text(
                        text = stringResource(R.string.omni_call_link_placeholder),
                        color = Color.White.copy(alpha = 0.36f),
                        fontSize = 14.sp,
                    )
                }
                BasicTextField(
                    value = url,
                    onValueChange = { if (it.length <= 2_048) url = it },
                    singleLine = true,
                    textStyle = TextStyle(color = Color.White, fontSize = 14.sp),
                    cursorBrush = SolidColor(Color.White),
                    keyboardOptions = KeyboardOptions(
                        keyboardType = KeyboardType.Uri,
                        imeAction = ImeAction.Send,
                    ),
                    keyboardActions = KeyboardActions(
                        onSend = {
                            val trimmed = url.trim()
                            if (trimmed.isNotEmpty()) onSubmit(trimmed)
                        },
                    ),
                    modifier = Modifier.fillMaxWidth(),
                )
            }
            Spacer(Modifier.height(16.dp))
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.End,
            ) {
                Box(
                    modifier = Modifier
                        .clip(CircleShape)
                        .clickable(role = Role.Button, onClick = onDismiss)
                        .padding(horizontal = 16.dp, vertical = 10.dp),
                ) {
                    Text(
                        text = stringResource(android.R.string.cancel),
                        color = Color.White.copy(alpha = 0.72f),
                        fontSize = 14.sp,
                        fontWeight = FontWeight.Medium,
                    )
                }
                Spacer(Modifier.width(8.dp))
                val canSend = url.trim().isNotEmpty()
                Box(
                    modifier = Modifier
                        .clip(CircleShape)
                        .background(if (canSend) Color.White else Color.White.copy(alpha = 0.2f))
                        .clickable(
                            enabled = canSend,
                            role = Role.Button,
                            onClick = { onSubmit(url.trim()) },
                        )
                        .padding(horizontal = 18.dp, vertical = 10.dp),
                ) {
                    Text(
                        text = stringResource(R.string.omni_call_link_send),
                        color = if (canSend) CallButtonActiveInk else Color.White.copy(alpha = 0.45f),
                        fontSize = 14.sp,
                        fontWeight = FontWeight.Medium,
                    )
                }
            }
        }
    }
}

@Composable
private fun FatalErrorOverlay(
    message: String,
    onRetry: () -> Unit,
    onEnd: () -> Unit,
) {
    val shape = MobiShapes.Card
    Box(
        modifier = Modifier
            .fillMaxSize()
            .background(Color.Black.copy(alpha = 0.62f))
            .clickable(
                interactionSource = remember { MutableInteractionSource() },
                indication = null,
                onClick = {},
            )
            .padding(horizontal = 24.dp),
        contentAlignment = Alignment.Center,
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .widthIn(max = 340.dp)
                .background(CallPopoverGlass, shape)
                .border(0.75.dp, Color.White.copy(alpha = 0.14f), shape)
                .padding(22.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
        ) {
            Text(
                text = stringResource(R.string.omni_vc_connect_failed),
                color = Color.White,
                fontSize = 16.sp,
                fontWeight = FontWeight.SemiBold,
                textAlign = TextAlign.Center,
            )
            Spacer(Modifier.height(10.dp))
            Text(
                text = message,
                color = Color.White.copy(alpha = 0.76f),
                fontSize = 13.5.sp,
                lineHeight = 20.sp,
                textAlign = TextAlign.Center,
            )
            Spacer(Modifier.height(20.dp))
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(10.dp),
            ) {
                Box(
                    modifier = Modifier
                        .weight(1f)
                        .height(44.dp)
                        .clip(CircleShape)
                        .background(Color.White.copy(alpha = 0.12f))
                        .clickable(role = Role.Button, onClick = onEnd),
                    contentAlignment = Alignment.Center,
                ) {
                    Text(
                        text = stringResource(R.string.omni_vc_label_hangup),
                        color = Color.White,
                        fontSize = 14.sp,
                        fontWeight = FontWeight.Medium,
                    )
                }
                Box(
                    modifier = Modifier
                        .weight(1f)
                        .height(44.dp)
                        .clip(CircleShape)
                        .background(Color.White)
                        .clickable(role = Role.Button, onClick = onRetry),
                    contentAlignment = Alignment.Center,
                ) {
                    Text(
                        text = stringResource(R.string.omni_vc_retry),
                        color = CallButtonActiveInk,
                        fontSize = 14.sp,
                        fontWeight = FontWeight.Medium,
                    )
                }
            }
        }
    }
}
