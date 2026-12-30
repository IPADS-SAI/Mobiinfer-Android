package com.mobiinfer.demo.ui.components

import androidx.compose.animation.core.FastOutSlowInEasing
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.tween
import androidx.compose.foundation.background
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.selection.selectable
import androidx.compose.foundation.selection.selectableGroup
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.shadow
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.mobiinfer.demo.ui.theme.LocalMobiColors
import com.mobiinfer.demo.ui.theme.MobiShapes
import kotlin.math.roundToInt

@Composable
fun MobiSegmentedControl(
    options: List<String>,
    selectedIndex: Int,
    onSelected: (Int) -> Unit,
    modifier: Modifier = Modifier,
    enabled: Boolean = true,
    groupLabel: String? = null,
) {
    if (options.size < 2) return
    val colors = LocalMobiColors.current
    val safeIndex = selectedIndex.coerceIn(options.indices)
    val thumbProgress by animateFloatAsState(
        targetValue = safeIndex.toFloat(),
        animationSpec = tween(durationMillis = 200, easing = FastOutSlowInEasing),
        label = "mobiSegmentThumb",
    )
    val interactionSource = remember { MutableInteractionSource() }
    Box(
        modifier = modifier
            .height(48.dp)
            .then(
                if (groupLabel != null) {
                    Modifier.semantics { contentDescription = groupLabel }
                } else {
                    Modifier
                }
            )
            .selectableGroup(),
        contentAlignment = Alignment.Center,
    ) {
        Box(
            modifier = Modifier
                .fillMaxWidth()
                .height(40.dp)
                .background(colors.segmentTrack, MobiShapes.Medium)
                .padding(2.dp),
        ) {
            BoxWithConstraints(Modifier.fillMaxSize()) {
                val thumbWidth = maxWidth / options.size
                val thumbTravelPx = with(LocalDensity.current) { thumbWidth.roundToPx() }
                Box(
                    modifier = Modifier
                        .offset { IntOffset((thumbTravelPx * thumbProgress).roundToInt(), 0) }
                        .width(thumbWidth)
                        .fillMaxHeight()
                        .then(
                            if (colors.segmentThumbShadow) {
                                Modifier.shadow(3.dp, CircleShape)
                            } else {
                                Modifier
                            }
                        )
                        .background(colors.segmentThumb, MobiShapes.Medium),
                )
            }
        }
        Row(Modifier.matchParentSize()) {
            options.forEachIndexed { index, label ->
                val selected = index == safeIndex
                Box(
                    modifier = Modifier
                        .weight(1f)
                        .fillMaxHeight()
                        .selectable(
                            selected = selected,
                            interactionSource = interactionSource,
                            indication = null,
                            enabled = enabled,
                            role = Role.RadioButton,
                            onClick = { onSelected(index) },
                        ),
                    contentAlignment = Alignment.Center,
                ) {
                    Text(
                        text = label,
                        color = when {
                            !enabled -> colors.textTertiary
                            selected -> colors.textPrimary
                            else -> colors.textSecondary
                        },
                        fontSize = 14.sp,
                        lineHeight = 20.sp,
                        fontWeight = FontWeight.Medium,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                    )
                }
            }
        }
    }
}
