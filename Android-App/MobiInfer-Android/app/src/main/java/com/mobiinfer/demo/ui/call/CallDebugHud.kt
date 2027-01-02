package com.mobiinfer.demo.ui.call

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.material3.Icon
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.runtime.withFrameNanos
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.lerp
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.mobiinfer.demo.R
import com.mobiinfer.demo.ui.theme.MobiShapes
import kotlin.math.PI
import kotlin.math.sin

private const val DEBUG_BAR_COUNT = 14

/**
 * Collapsible engineering telemetry panel (hidden by default; toggled via long-pressing
 * the call top bar, the quick menu, or Settings).
 */
@Composable
internal fun CallDebugHud(
    state: OmniCallUiState,
    audioProvider: () -> OmniCallAudioTelemetry,
    onClose: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val visionTelemetry = when {
        state.mode == OmniCallMode.SCREEN_SHARE && state.visionFrameSeq > 0L && state.visionEncodeMs > 0 ->
            stringResource(R.string.omni_vc_vision_synced_ms, state.visionFrameSeq, state.visionEncodeMs)
        state.cameraActive && state.visionFrameSeq > 0L && state.visionEncodeMs > 0 ->
            stringResource(R.string.omni_vc_vision_synced_ms, state.visionFrameSeq, state.visionEncodeMs)
        state.cameraActive && state.visionFrameSeq > 0L ->
            stringResource(R.string.omni_vc_vision_synced_seq, state.visionFrameSeq)
        state.cameraActive -> stringResource(R.string.omni_vc_vision_ready)
        else -> stringResource(R.string.omni_vc_vision_voice_only)
    }

    val shape = MobiShapes.Medium
    Column(
        modifier = modifier
            .fillMaxWidth()
            .background(Color(0xC8080B12), shape)
            .border(0.75.dp, Color.White.copy(alpha = 0.14f), shape)
            .padding(horizontal = 12.dp, vertical = 10.dp),
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween,
        ) {
            Row(
                verticalAlignment = Alignment.CenterVertically,
                modifier = Modifier.weight(1f),
            ) {
                Icon(
                    painter = painterResource(
                        if (state.cameraActive) R.drawable.ic_vc_eye else R.drawable.ic_vc_duplex_arrows,
                    ),
                    contentDescription = null,
                    tint = Color(0xFF94A3B8),
                    modifier = Modifier.size(13.dp),
                )
                Spacer(Modifier.width(5.dp))
                Text(
                    text = visionTelemetry,
                    color = Color(0xFFE2E8F0),
                    style = TextStyle(
                        fontSize = 11.sp,
                        fontWeight = FontWeight.Medium,
                        fontFeatureSettings = "tnum",
                    ),
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
            }
            Spacer(Modifier.width(8.dp))
            Box(
                modifier = Modifier
                    .size(24.dp)
                    .clip(CircleShape)
                    .background(Color.White.copy(alpha = 0.08f))
                    .clickable(
                        role = Role.Button,
                        onClickLabel = stringResource(R.string.sheet_close),
                        onClick = onClose,
                    ),
                contentAlignment = Alignment.Center,
            ) {
                Icon(
                    painter = painterResource(R.drawable.ic_close),
                    contentDescription = stringResource(R.string.sheet_close),
                    tint = Color(0xFFCBD5E1),
                    modifier = Modifier.size(13.dp),
                )
            }
        }

        Spacer(Modifier.height(6.dp))

        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween,
        ) {
            Text(
                text = stringResource(
                    if (state.micMuted) R.string.omni_vc_waveform_user_muted
                    else R.string.omni_vc_waveform_user_live,
                ),
                color = if (state.micMuted) Color(0xFF94A3B8) else Color(0xFF6EE7B7),
                fontSize = 10.5.sp,
                fontWeight = FontWeight.Medium,
            )
            Text(
                text = stringResource(R.string.omni_vc_waveform_duplex_badge),
                color = Color(0xFF94A3B8),
                fontSize = 10.sp,
                fontWeight = FontWeight.SemiBold,
            )
            Text(
                text = stringResource(R.string.omni_vc_waveform_ai_24k),
                color = Color(0xFF93C5FD),
                fontSize = 10.5.sp,
                fontWeight = FontWeight.Medium,
            )
        }

        Spacer(Modifier.height(4.dp))

        DualChannelMeterCanvas(
            micMuted = state.micMuted,
            audioProvider = audioProvider,
            modifier = Modifier
                .fillMaxWidth()
                .height(26.dp),
        )
    }
}

@Composable
private fun DualChannelMeterCanvas(
    micMuted: Boolean,
    audioProvider: () -> OmniCallAudioTelemetry,
    modifier: Modifier = Modifier,
) {
    val micBars = remember { FloatArray(DEBUG_BAR_COUNT) { 0.08f } }
    val aiBars = remember { FloatArray(DEBUG_BAR_COUNT) { 0.08f } }
    val currentMuted by rememberUpdatedState(micMuted)
    val currentAudioProvider by rememberUpdatedState(audioProvider)
    var tick by remember { mutableIntStateOf(0) }
    var bargeFlash by remember { mutableFloatStateOf(0f) }
    var lastNonce by remember { mutableLongStateOf(0L) }

    LaunchedEffect(Unit) {
        var lastSampleNs = 0L
        var lastFrameNs = 0L
        while (true) {
            withFrameNanos { nowNs ->
                val dt = if (lastFrameNs == 0L) 0.016f
                else ((nowNs - lastFrameNs) / 1_000_000_000f).coerceIn(0.004f, 0.05f)
                lastFrameNs = nowNs

                val telemetry = currentAudioProvider()
                if (telemetry.bargeInNonce != lastNonce && telemetry.bargeInNonce != 0L) {
                    lastNonce = telemetry.bargeInNonce
                    bargeFlash = 1f
                }
                if (bargeFlash > 0f) {
                    bargeFlash = (bargeFlash - dt * 1.8f).coerceAtLeast(0f)
                }

                if (nowNs - lastSampleNs >= 36_000_000L) {
                    lastSampleNs = nowNs
                    System.arraycopy(micBars, 1, micBars, 0, DEBUG_BAR_COUNT - 1)
                    micBars[DEBUG_BAR_COUNT - 1] = if (currentMuted) 0.06f
                    else telemetry.micLevel.coerceIn(0.07f, 1f)

                    System.arraycopy(aiBars, 1, aiBars, 0, DEBUG_BAR_COUNT - 1)
                    aiBars[DEBUG_BAR_COUNT - 1] = telemetry.aiLevel.coerceIn(0.07f, 1f)
                    tick++
                }
            }
        }
    }

    Canvas(modifier = modifier) {
        @Suppress("UNUSED_EXPRESSION")
        tick
        val w = size.width
        val h = size.height
        val centerGap = 16.dp.toPx()
        val trackWidth = ((w - centerGap) * 0.5f).coerceAtLeast(24f)
        val step = trackWidth / DEBUG_BAR_COUNT
        val barWidth = (step * 0.52f).coerceIn(2.dp.toPx(), 4.dp.toPx())
        val radius = CornerRadius(barWidth * 0.5f, barWidth * 0.5f)
        val minBarH = barWidth
        val cy = h * 0.5f

        val userActive = Color(0xFF34D399)
        val userMuted = Color(0xFF475569)
        val bargeAmber = Color(0xFFF59E0B)
        val aiSky = Color(0xFF60A5FA)
        val aiIndigo = Color(0xFF818CF8)

        // Left track: user microphone flowing inward.
        for (i in 0 until DEBUG_BAR_COUNT) {
            val level = micBars[i]
            val barH = (minBarH + (h - minBarH) * level).coerceAtLeast(minBarH)
            val x = step * (i + 0.5f) - barWidth * 0.5f
            val color = when {
                micMuted -> userMuted
                bargeFlash > 0.1f -> lerp(userActive, bargeAmber, bargeFlash * 0.75f)
                level > 0.14f -> userActive
                else -> userActive.copy(alpha = 0.45f)
            }
            drawRoundRect(
                color = color,
                topLeft = Offset(x, cy - barH * 0.5f),
                size = Size(barWidth, barH),
                cornerRadius = radius,
            )
        }

        // Center bridge dot.
        val bridgeColor = if (bargeFlash > 0.1f) bargeAmber else Color.White.copy(alpha = 0.25f)
        drawCircle(
            color = bridgeColor,
            radius = 2.5.dp.toPx(),
            center = Offset(w * 0.5f, cy),
        )

        // Right track: AI output mirrored outward.
        val rightStart = w * 0.5f + centerGap * 0.5f
        for (i in 0 until DEBUG_BAR_COUNT) {
            val sample = aiBars[DEBUG_BAR_COUNT - 1 - i]
            val env = 0.74f + 0.26f * sin((i + 1f) / (DEBUG_BAR_COUNT + 1f) * PI.toFloat())
            val level = (sample * env).coerceIn(0.07f, 1f)
            val barH = (minBarH + (h - minBarH) * level).coerceAtLeast(minBarH)
            val x = rightStart + step * (i + 0.5f) - barWidth * 0.5f
            val barColor = if (sample > 0.12f) {
                lerp(aiSky, aiIndigo, i.toFloat() / (DEBUG_BAR_COUNT - 1))
            } else {
                Color(0xFF475569).copy(alpha = 0.55f)
            }
            drawRoundRect(
                color = barColor,
                topLeft = Offset(x, cy - barH * 0.5f),
                size = Size(barWidth, barH),
                cornerRadius = radius,
            )
        }
    }
}
