package com.mobiinfer.demo

import android.graphics.SurfaceTexture
import android.media.MediaPlayer
import android.util.Log
import android.view.Surface
import android.view.TextureView
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.slideInVertically
import androidx.compose.animation.slideOutVertically
import androidx.compose.animation.core.FastOutSlowInEasing
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.tween
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.gestures.drag
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.material3.Icon
import androidx.compose.material3.Text
import androidx.compose.material3.ripple
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.runtime.withFrameNanos
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.shadow
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Shadow
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.graphics.lerp
import androidx.compose.ui.platform.LocalFocusManager
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.ProgressBarRangeInfo
import androidx.compose.ui.semantics.clearAndSetSemantics
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.progressBarRangeInfo
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.semantics.setProgress
import androidx.compose.ui.semantics.stateDescription
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.withStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.lifecycle.LifecycleOwner
import androidx.lifecycle.compose.LocalLifecycleOwner
import com.mobiinfer.demo.ui.components.MobiButtonKind
import com.mobiinfer.demo.ui.components.MobiIndeterminateBar
import com.mobiinfer.demo.ui.components.MobiPageScaffold
import com.mobiinfer.demo.ui.components.MobiPillButton
import com.mobiinfer.demo.ui.components.MobiSegmentedControl
import com.mobiinfer.demo.ui.components.MobiStatusText
import com.mobiinfer.demo.ui.components.MobiTextField
import com.mobiinfer.demo.ui.components.MobiTopBar
import com.mobiinfer.demo.ui.theme.LocalMobiColors
import com.mobiinfer.demo.ui.theme.MobiPlaybackColors
import com.mobiinfer.demo.ui.theme.MobiShapes
import com.mobiinfer.demo.ui.theme.MobiTheme
import com.mobiinfer.demo.ui.theme.clipContentTo
import kotlinx.coroutines.delay

private const val PREVIEW_TAG = "H3VideoPreview"
private const val PLAYBACK_SYNC_NANOS = 200_000_000L

@Composable
fun H3VideoScreen(
    prompt: String,
    selectedFrames: Int,
    busy: Boolean,
    generateEnabled: Boolean,
    statusText: String,
    videoPath: String?,
    outputPath: String?,
    saveVisible: Boolean,
    saveEnabled: Boolean,
    onPromptChange: (String) -> Unit,
    onFramesSelected: (Int) -> Unit,
    onGenerate: () -> Unit,
    onBack: () -> Unit,
    onSave: () -> Unit,
) {
    val dark = isSystemInDarkTheme()
    val fontScale = LocalDensity.current.fontScale
    val focusManager = LocalFocusManager.current
    val promptLabel = stringResource(R.string.h3_video_prompt_hint)
    val durationLabel = stringResource(R.string.h3_video_length_label)
    val scrollState = rememberScrollState()
    val hasResult = videoPath != null || !outputPath.isNullOrBlank() || saveVisible
    LaunchedEffect(videoPath) {
        if (videoPath.isNullOrBlank()) return@LaunchedEffect
        withFrameNanos { }
        scrollState.animateScrollTo(scrollState.maxValue)
    }
    MobiTheme(dark) {
        val c = LocalMobiColors.current
        MobiPageScaffold(
            topBar = {
                MobiTopBar(
                    title = stringResource(R.string.h3_video_title),
                    onBack = onBack,
                    backContentDescription = stringResource(R.string.h3_video_back),
                )
            },
            scrollState = scrollState,
            contentModifier = Modifier
                .padding(horizontal = 24.dp)
                .padding(
                    top = if (hasResult) 12.dp else 16.dp,
                    bottom = if (hasResult) 14.dp else 16.dp,
                ),
        ) {
            if (!hasResult) {
                Text(
                    text = stringResource(R.string.h3_video_subtitle),
                    modifier = Modifier.fillMaxWidth(),
                    style = TextStyle(
                        fontSize = 12.sp,
                        lineHeight = 16.sp,
                        fontFeatureSettings = "tnum",
                    ),
                    color = c.textTertiary,
                )
                Spacer(Modifier.height(28.dp))
            }
            Text(
                text = promptLabel,
                color = c.textSecondary,
                fontSize = 12.sp,
                lineHeight = 16.sp,
                fontWeight = FontWeight.Medium,
            )
            Spacer(Modifier.height(8.dp))
            MobiTextField(
                value = prompt,
                onValueChange = onPromptChange,
                enabled = !busy,
                label = promptLabel,
                minHeight = 192.dp,
            )
            Spacer(Modifier.height(20.dp))
            Text(
                text = durationLabel,
                color = c.textSecondary,
                fontSize = 12.sp,
                lineHeight = 16.sp,
                fontWeight = FontWeight.Medium,
            )
            Spacer(Modifier.height(4.dp))
            MobiSegmentedControl(
                options = listOf(
                    stringResource(R.string.h3_video_length_45s),
                    stringResource(R.string.h3_video_length_66s),
                ),
                selectedIndex = if (selectedFrames == H3VideoActivity.VIDEO_FRAMES_45S) 0 else 1,
                onSelected = { index ->
                    onFramesSelected(
                        if (index == 0) H3VideoActivity.VIDEO_FRAMES_45S
                        else H3VideoActivity.VIDEO_FRAMES_66S,
                    )
                },
                modifier = Modifier.fillMaxWidth(),
                enabled = !busy,
                groupLabel = durationLabel,
            )
            if (hasResult) {
                Spacer(Modifier.height(16.dp))
                MobiStatusText(text = statusText, modifier = Modifier.fillMaxWidth())
                if (busy) {
                    Spacer(Modifier.height(8.dp))
                    MobiIndeterminateBar()
                }
                Spacer(Modifier.height(16.dp))
                if (videoPath != null) {
                    Box(
                        modifier = Modifier
                            .fillMaxWidth()
                            .aspectRatio(16f / 9f)
                            .background(MobiPlaybackColors.VideoSurface, MobiShapes.Content)
                            .clipContentTo(MobiShapes.Content),
                    ) {
                        H3VideoPreview(
                            path = videoPath,
                            modifier = Modifier.fillMaxSize(),
                        )
                    }
                    Spacer(Modifier.height(8.dp))
                }
                if (!outputPath.isNullOrBlank()) {
                    Text(
                        text = outputPath.substringAfterLast('/'),
                        modifier = Modifier.fillMaxWidth(),
                        color = c.textTertiary,
                        fontSize = 12.sp,
                        lineHeight = 16.sp,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                        style = TextStyle(fontFeatureSettings = "tnum"),
                    )
                    Spacer(Modifier.height(if (saveVisible) 14.dp else 20.dp))
                }
                if (saveVisible) {
                    BoxWithConstraints(Modifier.fillMaxWidth()) {
                        val stackButtons = fontScale > 1.1f || maxWidth < 296.dp
                        if (stackButtons) {
                            Column(
                                modifier = Modifier.fillMaxWidth(),
                                verticalArrangement = Arrangement.spacedBy(8.dp),
                            ) {
                                MobiPillButton(
                                    text = stringResource(
                                        if (busy) R.string.h3_video_generating_short
                                        else R.string.h3_video_regenerate,
                                    ),
                                    onClick = {
                                        focusManager.clearFocus()
                                        onGenerate()
                                    },
                                    enabled = generateEnabled && !busy,
                                    kind = MobiButtonKind.Secondary,
                                    modifier = Modifier.fillMaxWidth(),
                                    horizontalPadding = 16.dp,
                                )
                                MobiPillButton(
                                    text = stringResource(R.string.h3_video_save),
                                    onClick = onSave,
                                    enabled = saveEnabled,
                                    kind = MobiButtonKind.Primary,
                                    modifier = Modifier.fillMaxWidth(),
                                    horizontalPadding = 16.dp,
                                )
                            }
                        } else {
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.spacedBy(8.dp),
                            ) {
                                MobiPillButton(
                                    text = stringResource(
                                        if (busy) R.string.h3_video_generating_short
                                        else R.string.h3_video_regenerate,
                                    ),
                                    onClick = {
                                        focusManager.clearFocus()
                                        onGenerate()
                                    },
                                    enabled = generateEnabled && !busy,
                                    kind = MobiButtonKind.Secondary,
                                    modifier = Modifier.weight(1f),
                                    horizontalPadding = 12.dp,
                                )
                                MobiPillButton(
                                    text = stringResource(R.string.h3_video_save),
                                    onClick = onSave,
                                    enabled = saveEnabled,
                                    kind = MobiButtonKind.Primary,
                                    modifier = Modifier.weight(1f),
                                    horizontalPadding = 12.dp,
                                )
                            }
                        }
                    }
                    Spacer(Modifier.height(18.dp))
                }
            } else {
                Spacer(Modifier.height(22.dp))
                MobiPillButton(
                    text = stringResource(
                        if (busy) R.string.h3_video_generating_short
                        else R.string.h3_video_generate,
                    ),
                    onClick = {
                        focusManager.clearFocus()
                        onGenerate()
                    },
                    enabled = generateEnabled && !busy,
                    kind = MobiButtonKind.Primary,
                    modifier = Modifier.fillMaxWidth(),
                    horizontalPadding = 16.dp,
                )
                if (busy) {
                    Spacer(Modifier.height(14.dp))
                    MobiIndeterminateBar()
                    Spacer(Modifier.height(12.dp))
                    MobiStatusText(text = statusText, modifier = Modifier.fillMaxWidth())
                    Spacer(Modifier.height(24.dp))
                } else {
                    Spacer(Modifier.height(14.dp))
                    MobiStatusText(text = statusText, modifier = Modifier.fillMaxWidth())
                    Spacer(Modifier.height(24.dp))
                }
            }
            Text(
                text = stringResource(R.string.h3_video_license_note),
                modifier = Modifier.fillMaxWidth(),
                color = c.textTertiary,
                fontSize = 11.sp,
                lineHeight = 16.sp,
            )
        }
    }
}

private class H3PreviewSessionRef {
    var session: H3PreviewSession? = null
}

private class H3PreviewUiState {
    var prepared by mutableStateOf(false)
    var playing by mutableStateOf(false)
    var muted by mutableStateOf(false)
    var controlsVisible by mutableStateOf(false)
    var positionMs by mutableIntStateOf(0)
    var durationMs by mutableIntStateOf(0)
    var isSeeking by mutableStateOf(false)
    var seekCounter by mutableIntStateOf(0)
}

private class H3PreviewUi {
    var session: H3PreviewSession? = null
}

@Composable
private fun H3VideoPreview(path: String, modifier: Modifier) {
    val lifecycleOwner = LocalLifecycleOwner.current
    val sessionRef = remember { H3PreviewSessionRef() }
    val state = remember(path, lifecycleOwner) { H3PreviewUiState() }
    val previewLabel = stringResource(R.string.h3_video_preview)
    val toggleControlsLabel = stringResource(R.string.h3_video_toggle_controls)
    val interactionSource = remember { MutableInteractionSource() }
    val controlsSlidePx = with(LocalDensity.current) { 4.dp.roundToPx() }
    LaunchedEffect(state, state.prepared) {
        var anchorNanos = 0L
        var anchorPositionMs = 0
        var lastSyncNanos = 0L
        var lastSeekCounter = state.seekCounter
        while (state.prepared) {
            val session = sessionRef.session
            if (session == null) {
                delay(120)
                continue
            }
            if (state.isSeeking) {
                anchorNanos = 0L
                lastSyncNanos = 0L
                delay(16)
                continue
            }
            if (lastSeekCounter != state.seekCounter) {
                lastSeekCounter = state.seekCounter
                anchorNanos = 0L
                lastSyncNanos = 0L
            }
            val duration = session.duration()
            if (duration > 0 && state.durationMs != duration) {
                state.durationMs = duration
            }
            if (state.playing) {
                val frameNanos = withFrameNanos { it }
                if (!state.playing) continue
                if (anchorNanos == 0L || frameNanos - lastSyncNanos >= PLAYBACK_SYNC_NANOS) {
                    anchorPositionMs = session.currentPosition()
                    anchorNanos = frameNanos
                    lastSyncNanos = frameNanos
                }
                val elapsedMs = ((frameNanos - anchorNanos) / 1_000_000L).toInt()
                var position = anchorPositionMs + elapsedMs
                if (duration > 0 && position >= duration) {
                    anchorPositionMs = session.currentPosition()
                    anchorNanos = frameNanos
                    lastSyncNanos = frameNanos
                    position = anchorPositionMs
                }
                state.positionMs = if (duration > 0) position.coerceIn(0, duration) else position
            } else {
                anchorNanos = 0L
                lastSyncNanos = 0L
                state.positionMs = session.currentPosition()
                delay(120)
            }
        }
    }
    LaunchedEffect(state.controlsVisible, state.playing, state.isSeeking) {
        if (state.controlsVisible && state.playing && !state.isSeeking) {
            delay(3000)
            state.controlsVisible = false
        }
    }
    Box(modifier = modifier) {
        AndroidView(
            modifier = Modifier.fillMaxSize(),
            factory = { ctx ->
                TextureView(ctx).apply {
                    isOpaque = true
                    tag = H3PreviewUi()
                }
            },
            update = { view ->
                val ui = view.tag as? H3PreviewUi ?: return@AndroidView
                val current = ui.session
                if (current != null && current.path == path && current.lifecycleOwner === lifecycleOwner) {
                    return@AndroidView
                }
                val previous = sessionRef.session
                current?.release()
                if (previous !== current) previous?.release()
                val session = H3PreviewSession.create(path, state, lifecycleOwner)
                ui.session = session
                sessionRef.session = session
                if (session != null) {
                    view.surfaceTextureListener = session
                    if (view.isAvailable) {
                        view.surfaceTexture?.let {
                            session.onSurfaceTextureAvailable(it, view.width, view.height)
                        }
                    }
                } else {
                    view.surfaceTextureListener = null
                }
            },
            onRelease = { view ->
                val ui = view.tag as? H3PreviewUi
                val session = ui?.session
                session?.release()
                if (sessionRef.session === session) sessionRef.session = null
                ui?.session = null
                view.surfaceTextureListener = null
                view.tag = null
            },
        )
        Box(
            modifier = Modifier
                .fillMaxSize()
                .clickable(
                    interactionSource = interactionSource,
                    indication = null,
                    onClickLabel = toggleControlsLabel,
                    role = Role.Button,
                ) { state.controlsVisible = !state.controlsVisible }
                .semantics { contentDescription = previewLabel },
        )
        AnimatedVisibility(
            visible = state.controlsVisible,
            modifier = Modifier.align(Alignment.BottomCenter),
            enter = fadeIn(
                animationSpec = tween(180, easing = FastOutSlowInEasing),
            ) + slideInVertically(
                animationSpec = tween(180, easing = FastOutSlowInEasing),
                initialOffsetY = { controlsSlidePx },
            ),
            exit = fadeOut(
                animationSpec = tween(180, easing = FastOutSlowInEasing),
            ) + slideOutVertically(
                animationSpec = tween(180, easing = FastOutSlowInEasing),
                targetOffsetY = { controlsSlidePx },
            ),
        ) {
            H3PlaybackControls(
                state = state,
                onTogglePlay = { sessionRef.session?.togglePlayPause() },
                onToggleMute = {
                    val next = !state.muted
                    state.muted = next
                    sessionRef.session?.applyMuted()
                },
                onSeek = { ms -> sessionRef.session?.seekTo(ms) },
            )
        }
    }
}

@Composable
private fun H3PlaybackControls(
    state: H3PreviewUiState,
    onTogglePlay: () -> Unit,
    onToggleMute: () -> Unit,
    onSeek: (Int) -> Unit,
) {
    val duration = state.durationMs.coerceAtLeast(1)
    val position = state.positionMs.coerceIn(0, duration)
    val morph by animateFloatAsState(
        targetValue = if (state.isSeeking) 1f else 0f,
        animationSpec = tween(durationMillis = 160, easing = FastOutSlowInEasing),
        label = "h3SeekMorph",
    )
    val playInteraction = remember { MutableInteractionSource() }
    val muteInteraction = remember { MutableInteractionSource() }
    val scrimHeight = 88.dp + 32.dp * morph
    Box(
        modifier = Modifier
            .fillMaxWidth()
            .height(120.dp),
    ) {
        Box(
            modifier = Modifier
                .align(Alignment.BottomCenter)
                .fillMaxWidth()
                .height(scrimHeight)
                .background(
                    Brush.verticalGradient(
                        colorStops = arrayOf(
                            0f to MobiPlaybackColors.ScrimStart,
                            0.20f to MobiPlaybackColors.scrim(0.12f),
                            0.40f to MobiPlaybackColors.scrim(0.30f),
                            0.58f to MobiPlaybackColors.scrim(0.48f),
                            0.75f to MobiPlaybackColors.scrim(0.62f),
                            0.90f to MobiPlaybackColors.scrim(0.72f),
                            1f to MobiPlaybackColors.scrim(0.80f),
                        ),
                    ),
                ),
        )
        Box(
            modifier = Modifier
                .align(Alignment.BottomCenter)
                .fillMaxWidth()
                .height(48.dp),
        ) {
            Row(
                modifier = Modifier
                    .fillMaxSize()
                    .padding(horizontal = 8.dp)
                    .graphicsLayer { alpha = 1f - morph }
                    .then(
                        if (morph > 0.5f) Modifier.clearAndSetSemantics {} else Modifier
                    ),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                H3PlaybackButton(
                    onClick = onTogglePlay,
                    contentDescription = stringResource(
                        if (state.playing) R.string.h3_video_pause else R.string.h3_video_play
                    ),
                    iconRes = if (state.playing) R.drawable.ic_pause_rounded else R.drawable.ic_play_rounded,
                    iconSize = 34.dp,
                    enabled = morph < 0.5f,
                    interactionSource = playInteraction,
                )
                H3PlaybackTime(
                    positionMs = position,
                    durationMs = duration,
                    modifier = Modifier.offset(y = (-4).dp),
                )
                Spacer(Modifier.weight(1f))
                H3PlaybackButton(
                    onClick = onToggleMute,
                    contentDescription = stringResource(
                        if (state.muted) R.string.h3_video_unmute else R.string.h3_video_mute
                    ),
                    iconRes = if (state.muted) R.drawable.ic_volume_off else R.drawable.ic_volume_up,
                    iconSize = 26.dp,
                    enabled = morph < 0.5f,
                    interactionSource = muteInteraction,
                )
            }
        }
        H3VideoSeekBar(
            positionMs = position,
            durationMs = duration,
            morph = morph,
            onSeek = onSeek,
            onSeekingChange = { state.isSeeking = it },
            modifier = Modifier.fillMaxSize(),
        )
        Box(
            modifier = Modifier
                .align(Alignment.BottomCenter)
                .padding(bottom = 48.dp)
                .graphicsLayer {
                    alpha = morph
                    val scale = 1f + 0.47f * morph
                    scaleX = scale
                    scaleY = scale
                }
                .then(
                    if (morph < 0.01f) Modifier.clearAndSetSemantics {} else Modifier
                ),
        ) {
            H3PlaybackTime(positionMs = position, durationMs = duration)
        }
    }
}

@Composable
private fun H3PlaybackButton(
    onClick: () -> Unit,
    contentDescription: String,
    iconRes: Int,
    iconSize: Dp,
    enabled: Boolean,
    interactionSource: MutableInteractionSource,
) {
    Box(
        modifier = Modifier
            .size(48.dp)
            .clip(CircleShape)
            .clickable(
                interactionSource = interactionSource,
                indication = ripple(color = MobiPlaybackColors.PressRipple),
                enabled = enabled,
                onClickLabel = contentDescription,
                role = Role.Button,
                onClick = onClick,
            ),
        contentAlignment = Alignment.Center,
    ) {
        Icon(
            painter = painterResource(iconRes),
            contentDescription = contentDescription,
            tint = MobiPlaybackColors.Ink,
            modifier = Modifier.size(iconSize),
        )
    }
}

@Composable
private fun H3PlaybackTime(
    positionMs: Int,
    durationMs: Int,
    modifier: Modifier = Modifier,
) {
    val textStyle = TextStyle(
        fontSize = 12.sp,
        lineHeight = 16.sp,
        fontFeatureSettings = "tnum",
        shadow = Shadow(
            color = MobiPlaybackColors.inkShadow(0.35f),
            offset = Offset(0f, 1f),
            blurRadius = 2f,
        ),
    )
    Text(
        text = buildAnnotatedString {
            append(formatPlaybackTime(positionMs))
            withStyle(SpanStyle(color = MobiPlaybackColors.InkSecondary)) {
                append(" / ")
                append(formatPlaybackTime(durationMs))
            }
        },
        modifier = modifier,
        color = MobiPlaybackColors.Ink,
        style = textStyle,
        maxLines = 1,
    )
}

@Composable
private fun H3VideoSeekBar(
    positionMs: Int,
    durationMs: Int,
    morph: Float,
    onSeek: (Int) -> Unit,
    onSeekingChange: (Boolean) -> Unit,
    modifier: Modifier = Modifier,
) {
    val fraction = if (durationMs <= 0) 0f else (positionMs.toFloat() / durationMs).coerceIn(0f, 1f)
    var barWidthPx by remember { mutableIntStateOf(0) }
    val seekLabel = stringResource(R.string.h3_video_seek)
    val outerHeight = 4.dp + 16.dp * morph
    val outerMargin = 52.dp - 8.dp * morph
    val innerInsetH = 8.dp * morph
    val innerInsetV = 4.dp * morph
    val bottomMargin = 14.dp - outerHeight / 2
    val trackColor = lerp(
        MobiPlaybackColors.TrackIdle,
        MobiPlaybackColors.TrackActive,
        morph,
    )
    fun seekAt(x: Float) {
        if (barWidthPx <= 0 || durationMs <= 0) return
        val target = (x / barWidthPx).coerceIn(0f, 1f)
        onSeek((target * durationMs).toInt())
    }
    DisposableEffect(Unit) {
        onDispose { onSeekingChange(false) }
    }
    Box(modifier = modifier) {
        Box(
            modifier = Modifier
                .align(Alignment.BottomCenter)
                .padding(bottom = bottomMargin)
                .fillMaxWidth()
                .padding(horizontal = outerMargin)
                .height(outerHeight)
                .shadow(
                    elevation = 12.dp * morph,
                    shape = CircleShape,
                    ambientColor = MobiPlaybackColors.inkShadow(0.35f),
                    spotColor = MobiPlaybackColors.inkShadow(0.45f),
                )
                .background(trackColor, CircleShape)
                .then(
                    if (morph > 0.01f) {
                        Modifier.border(1.dp, MobiPlaybackColors.capsuleBorder(0.12f * morph), CircleShape)
                    } else {
                        Modifier
                    }
                ),
        ) {
            BoxWithConstraints(
                modifier = Modifier
                    .fillMaxSize()
                    .padding(horizontal = innerInsetH, vertical = innerInsetV),
            ) {
                val minFillWidth = when {
                    morph > 0f -> 4.dp * morph
                    fraction > 0f -> 4.dp
                    else -> 0.dp
                }
                val fillWidth = (maxWidth * fraction).coerceAtLeast(minFillWidth)
                Box(
                    modifier = Modifier
                        .width(fillWidth)
                        .fillMaxHeight()
                        .clip(CircleShape)
                        .background(MobiPlaybackColors.Ink),
                )
            }
        }
        Box(
            modifier = Modifier
                .align(Alignment.BottomCenter)
                .fillMaxWidth()
                .padding(horizontal = 52.dp)
                .height(48.dp)
                .onSizeChanged { barWidthPx = it.width }
                .semantics {
                    contentDescription = seekLabel
                    stateDescription = "${formatPlaybackTime(positionMs)} / ${formatPlaybackTime(durationMs)}"
                    progressBarRangeInfo = ProgressBarRangeInfo(fraction, 0f..1f)
                    setProgress { target ->
                        onSeek((target.coerceIn(0f, 1f) * durationMs).toInt())
                        true
                    }
                }
                .pointerInput(durationMs) {
                    if (durationMs <= 0) return@pointerInput
                    awaitEachGesture {
                        val down = awaitFirstDown(requireUnconsumed = false)
                        down.consume()
                        onSeekingChange(true)
                        try {
                            seekAt(down.position.x)
                            drag(down.id) { change ->
                                seekAt(change.position.x)
                                change.consume()
                            }
                        } finally {
                            onSeekingChange(false)
                        }
                    }
                },
        )
    }
}
private fun formatPlaybackTime(ms: Int): String {
    val totalSeconds = (ms.coerceAtLeast(0)) / 1000
    return "%02d:%02d".format(totalSeconds / 60, totalSeconds % 60)
}

private class H3PreviewSession private constructor(
    val path: String,
    private val state: H3PreviewUiState,
    val lifecycleOwner: LifecycleOwner,
) : TextureView.SurfaceTextureListener {

    // The view, lifecycle observer, and player callbacks all run on the main thread.
    private val player = MediaPlayer()
    private var surface: Surface? = null
    private var prepared = false
    private var released = false
    private var isResumed = lifecycleOwner.lifecycle.currentState.isAtLeast(Lifecycle.State.RESUMED)
    private var userPaused = false
    private val lifecycleObserver = LifecycleEventObserver { _, event ->
        when (event) {
            Lifecycle.Event.ON_RESUME -> {
                isResumed = true
                maybeStart()
            }
            Lifecycle.Event.ON_PAUSE, Lifecycle.Event.ON_STOP -> {
                isResumed = false
                pauseIfPlaying()
            }
            Lifecycle.Event.ON_DESTROY -> release()
            else -> Unit
        }
    }

    init {
        player.setOnPreparedListener {
            if (released) return@setOnPreparedListener
            prepared = true
            if (surface != null && !bindSurface()) return@setOnPreparedListener
            state.durationMs = duration()
            applyMuted()
            state.prepared = true
            maybeStart()
        }
        player.setOnErrorListener { _, what, extra ->
            Log.e(PREVIEW_TAG, "MediaPlayer error $what/$extra")
            release()
            true
        }
    }

    private fun startPlayer() {
        player.setDataSource(path)
        player.isLooping = true
        player.prepareAsync()
    }

    private fun maybeStart() {
        if (released || !prepared || !isResumed || userPaused || surface?.isValid != true || state.playing) {
            return
        }
        try {
            player.start()
            state.playing = true
        } catch (e: IllegalStateException) {
            Log.e(PREVIEW_TAG, "Unable to start video preview", e)
            release()
        }
    }

    fun togglePlayPause() {
        if (released || !prepared || !isResumed) return
        userPaused = state.playing
        if (userPaused) {
            pauseIfPlaying()
        } else {
            maybeStart()
        }
    }

    private fun pauseIfPlaying() {
        // isPlaying can lag behind a successful start, including during ON_PAUSE.
        if (released || !prepared || !state.playing) return
        try {
            player.pause()
            state.playing = false
        } catch (e: IllegalStateException) {
            Log.e(PREVIEW_TAG, "Unable to pause video preview", e)
            release()
        }
    }

    fun currentPosition(): Int =
        if (!released && prepared) runCatching { player.currentPosition }.getOrDefault(0) else 0

    fun duration(): Int =
        if (!released && prepared) runCatching { player.duration }.getOrDefault(0) else 0

    fun seekTo(pos: Int) {
        if (!released && prepared) {
            runCatching { player.seekTo(pos) }
            state.positionMs = pos
            state.seekCounter++
        }
    }

    fun applyMuted() {
        if (released || !prepared) return
        val volume = if (state.muted) 0f else 1f
        runCatching { player.setVolume(volume, volume) }
    }

    fun release() {
        if (released) return
        released = true
        lifecycleOwner.lifecycle.removeObserver(lifecycleObserver)
        state.playing = false
        state.prepared = false
        runCatching { player.release() }
        surface?.release()
        surface = null
    }

    private fun attachSurface(texture: SurfaceTexture) {
        if (released) return
        val previous = surface
        surface = Surface(texture)
        if (prepared && bindSurface()) maybeStart()
        previous?.release()
    }

    private fun bindSurface(): Boolean {
        return try {
            player.setSurface(surface)
            true
        } catch (e: RuntimeException) {
            Log.e(PREVIEW_TAG, "Unable to set video preview surface", e)
            release()
            false
        }
    }

    override fun onSurfaceTextureAvailable(surface: SurfaceTexture, width: Int, height: Int) {
        attachSurface(surface)
    }

    override fun onSurfaceTextureSizeChanged(surface: SurfaceTexture, width: Int, height: Int) = Unit

    override fun onSurfaceTextureDestroyed(surface: SurfaceTexture): Boolean {
        pauseIfPlaying()
        val previous = this.surface
        this.surface = null
        if (!released && prepared) bindSurface()
        previous?.release()
        return true
    }

    override fun onSurfaceTextureUpdated(surface: SurfaceTexture) = Unit

    companion object {
        fun create(
            path: String,
            state: H3PreviewUiState,
            lifecycleOwner: LifecycleOwner,
        ): H3PreviewSession? {
            if (lifecycleOwner.lifecycle.currentState == Lifecycle.State.DESTROYED) return null
            val session = H3PreviewSession(path, state, lifecycleOwner)
            return try {
                session.startPlayer()
                lifecycleOwner.lifecycle.addObserver(session.lifecycleObserver)
                session
            } catch (e: Exception) {
                Log.e(PREVIEW_TAG, "Unable to open video preview", e)
                session.release()
                null
            }
        }
    }
}
