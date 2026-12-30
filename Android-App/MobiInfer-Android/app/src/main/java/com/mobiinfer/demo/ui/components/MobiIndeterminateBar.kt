package com.mobiinfer.demo.ui.components

import androidx.compose.animation.core.CubicBezierEasing
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.tween
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.semantics.ProgressBarRangeInfo
import androidx.compose.ui.semantics.progressBarRangeInfo
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.dp
import com.mobiinfer.demo.ui.theme.LocalMobiColors
import kotlin.math.roundToInt

@Composable
fun MobiIndeterminateBar(modifier: Modifier = Modifier) {
    val colors = LocalMobiColors.current
    val transition = rememberInfiniteTransition(label = "mobiIndeterminate")
    val progress by transition.animateFloat(
        initialValue = 0f,
        targetValue = 1f,
        animationSpec = infiniteRepeatable(
            animation = tween(
                durationMillis = 1800,
                easing = CubicBezierEasing(0.4f, 0f, 0.2f, 1f),
            ),
        ),
        label = "mobiIndeterminateSweep",
    )
    Box(
        modifier = modifier
            .fillMaxWidth()
            .height(4.dp)
            .clip(CircleShape)
            .background(colors.progressTrack)
            .semantics { progressBarRangeInfo = ProgressBarRangeInfo.Indeterminate },
    ) {
        BoxWithConstraints(Modifier.fillMaxSize()) {
            val barWidth = maxWidth * 0.38f
            val travel = maxWidth + barWidth
            val offsetX = with(LocalDensity.current) {
                (-barWidth + travel * progress).toPx().roundToInt()
            }
            Box(
                modifier = Modifier
                    .offset { IntOffset(offsetX, 0) }
                    .width(barWidth)
                    .fillMaxHeight()
                    .clip(CircleShape)
                    .background(colors.textPrimary),
            )
        }
    }
}
