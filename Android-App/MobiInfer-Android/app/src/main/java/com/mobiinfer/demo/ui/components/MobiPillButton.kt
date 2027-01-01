package com.mobiinfer.demo.ui.components

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.indication
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.material3.Text
import androidx.compose.material3.ripple
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.mobiinfer.demo.ui.theme.LocalMobiColors

enum class MobiButtonKind {
    Primary,
    Secondary,
}

@Composable
fun MobiPillButton(
    text: String,
    onClick: () -> Unit,
    enabled: Boolean,
    kind: MobiButtonKind,
    modifier: Modifier = Modifier,
    horizontalPadding: Dp = 16.dp,
) {
    val colors = LocalMobiColors.current
    val interactionSource = remember { MutableInteractionSource() }
    val containerColor = when (kind) {
        MobiButtonKind.Primary -> if (enabled) colors.primaryBg else colors.actionBg
        MobiButtonKind.Secondary -> colors.background
    }
    val contentColor = when {
        kind == MobiButtonKind.Primary -> if (enabled) colors.primaryText else colors.textTertiary
        enabled -> colors.textPrimary
        else -> colors.textTertiary
    }
    val borderColor = if (kind == MobiButtonKind.Secondary) {
        if (enabled) colors.textPrimary else colors.border
    } else {
        null
    }
    val rippleColor = when (kind) {
        MobiButtonKind.Primary -> colors.primaryText.copy(alpha = 0.16f)
        MobiButtonKind.Secondary -> colors.textPrimary.copy(alpha = 0.10f)
    }
    Box(
        modifier = modifier
            .height(48.dp)
            .clickable(
                interactionSource = interactionSource,
                indication = null,
                enabled = enabled,
                role = Role.Button,
                onClick = onClick,
            ),
        contentAlignment = Alignment.Center,
    ) {
        Box(
            modifier = Modifier
                .fillMaxWidth()
                .height(44.dp)
                .clip(CircleShape)
                .background(containerColor)
                .indication(interactionSource, ripple(color = rippleColor))
                .then(
                    if (borderColor != null) {
                        Modifier.border(1.5.dp, borderColor, CircleShape)
                    } else {
                        Modifier
                    }
                )
                .padding(horizontal = horizontalPadding),
            contentAlignment = Alignment.Center,
        ) {
            Text(
                text = text,
                color = contentColor,
                fontSize = 16.sp,
                lineHeight = 24.sp,
                fontWeight = androidx.compose.ui.text.font.FontWeight.Medium,
                letterSpacing = 0.sp,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
            )
        }
    }
}
