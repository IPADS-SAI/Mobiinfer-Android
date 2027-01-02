package com.mobiinfer.demo.ui.components

import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Text
import androidx.compose.material3.ripple
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.shadow
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalConfiguration
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.window.Dialog
import androidx.compose.ui.window.DialogProperties
import com.mobiinfer.demo.ui.theme.LocalMobiColors
import com.mobiinfer.demo.ui.theme.MobiShapes
import kotlinx.coroutines.delay

/**
 * Shared destructive confirmation dialog with two equal-width pill actions.
 *
 * Layout keeps the title and message on a shared inset, with the buttons on
 * the outer padding line. The title is single-line; message paragraphs are
 * split on blank lines, separated by one body line height (20sp, scaled with
 * font size), and capped at eight line heights in total, scrolling inside that
 * bound to keep the card within a fixed share of the screen height.
 *
 * Dismiss is the left pill and the destructive action is the right pill at
 * default font scale. Both pills share the same neutral surface; the
 * destructive action uses the destructive text color. When the system font
 * scale exceeds 1.1 the actions stack vertically at full width so longer
 * translations stay readable. An optional [warningText] is rendered as a
 * separate warning paragraph in that same color. When [countdownSeconds] is
 * greater than zero, the destructive action stays disabled and shows the
 * remaining seconds before it can be pressed.
 */
@Composable
fun MobiConfirmDialog(
    title: String,
    message: String,
    confirmText: String,
    dismissText: String,
    onConfirm: () -> Unit,
    onDismiss: () -> Unit,
    modifier: Modifier = Modifier,
    warningText: String? = null,
    countdownSeconds: Int = 0,
) {
    val colors = LocalMobiColors.current
    val shape = MobiShapes.Dialog
    val density = LocalDensity.current
    val titleLineHeight = with(density) { 24.sp.toDp() }
    val bodyLineHeight = with(density) { 20.sp.toDp() }
    val buttonLineHeight = with(density) { 24.sp.toDp() }
    val buttonHeight = maxOf(44.dp, buttonLineHeight)
    val stackButtons = density.fontScale > 1.1f
    val buttonsHeight = if (stackButtons) buttonHeight * 2 + 8.dp else buttonHeight
    val maxCardHeight = LocalConfiguration.current.screenHeightDp.dp * 0.72f
    val chromeHeight = 14.dp + 8.dp + titleLineHeight + 8.dp + 22.dp + buttonsHeight + 14.dp
    val bodyMaxHeight = minOf(
        bodyLineHeight * 8f,
        (maxCardHeight - chromeHeight).coerceAtLeast(bodyLineHeight * 2f),
    )
    val bodyScrollState = rememberScrollState()
    val paragraphs = remember(message, warningText) {
        buildList {
            message
                .trim()
                .split(Regex("\\n\\s*\\n+"))
                .map { it.trim() }
                .filter { it.isNotEmpty() }
                .forEach { add(it to false) }
            warningText
                ?.trim()
                ?.takeIf { it.isNotEmpty() }
                ?.split(Regex("\\n\\s*\\n+"))
                ?.map { it.trim() }
                ?.filter { it.isNotEmpty() }
                ?.forEach { add(it to true) }
        }
    }
    val countdownTotal = countdownSeconds.coerceAtLeast(0)
    var remainingSeconds by remember(countdownTotal) { mutableIntStateOf(countdownTotal) }
    LaunchedEffect(countdownTotal) {
        remainingSeconds = countdownTotal
        while (remainingSeconds > 0) {
            delay(1_000L)
            remainingSeconds -= 1
        }
    }
    val confirmEnabled = remainingSeconds <= 0

    Dialog(
        onDismissRequest = onDismiss,
        properties = DialogProperties(
            dismissOnBackPress = true,
            dismissOnClickOutside = true,
            usePlatformDefaultWidth = false,
        ),
    ) {
        Column(
            modifier = modifier
                .width(280.dp)
                .shadow(
                    elevation = 12.dp,
                    shape = RoundedCornerShape(34.dp),
                    clip = false,
                )
                .background(colors.surface, shape)
                .padding(14.dp),
        ) {
            Text(
                text = title,
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(start = 8.dp, top = 8.dp, end = 8.dp),
                color = colors.textPrimary,
                style = TextStyle(
                    fontSize = 17.sp,
                    lineHeight = 24.sp,
                    fontWeight = FontWeight.Medium,
                ),
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
            )
            if (paragraphs.isNotEmpty()) {
                Column(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(start = 8.dp, top = 8.dp, end = 8.dp)
                        .heightIn(max = bodyMaxHeight)
                        .verticalScroll(bodyScrollState),
                    verticalArrangement = Arrangement.spacedBy(bodyLineHeight),
                ) {
                    paragraphs.forEach { (paragraph, isWarning) ->
                        Text(
                            text = paragraph,
                            modifier = Modifier.fillMaxWidth(),
                            color = if (isWarning) colors.textDestructive else colors.textSecondary,
                            style = TextStyle(
                                fontSize = 14.sp,
                                lineHeight = 20.sp,
                                fontWeight = FontWeight.Normal,
                            ),
                        )
                    }
                }
            }
            Spacer(Modifier.height(22.dp))
            val confirmLabel = if (remainingSeconds > 0) "$confirmText ($remainingSeconds)" else confirmText
            if (stackButtons) {
                Column(
                    modifier = Modifier.fillMaxWidth(),
                    verticalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    MobiConfirmDialogButton(
                        text = dismissText,
                        contentColor = colors.textPrimary,
                        onClick = onDismiss,
                        modifier = Modifier.fillMaxWidth(),
                    )
                    MobiConfirmDialogButton(
                        text = confirmLabel,
                        contentColor = colors.textDestructive,
                        enabled = confirmEnabled,
                        onClick = onConfirm,
                        modifier = Modifier.fillMaxWidth(),
                    )
                }
            } else {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    MobiConfirmDialogButton(
                        text = dismissText,
                        contentColor = colors.textPrimary,
                        onClick = onDismiss,
                        modifier = Modifier.weight(1f),
                    )
                    MobiConfirmDialogButton(
                        text = confirmLabel,
                        contentColor = colors.textDestructive,
                        enabled = confirmEnabled,
                        onClick = onConfirm,
                        modifier = Modifier.weight(1f),
                    )
                }
            }
        }
    }
}

@Composable
private fun MobiConfirmDialogButton(
    text: String,
    contentColor: Color,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
    enabled: Boolean = true,
) {
    val colors = LocalMobiColors.current
    val interactionSource = remember { MutableInteractionSource() }
    val resolvedContentColor = if (enabled) contentColor else colors.textTertiary
    Box(
        modifier = modifier
            .heightIn(min = 44.dp)
            .clip(CircleShape)
            .background(colors.actionBg)
            .clickable(
                interactionSource = interactionSource,
                indication = ripple(color = colors.textPrimary.copy(alpha = 0.10f)),
                role = Role.Button,
                enabled = enabled,
                onClick = onClick,
            )
            .padding(horizontal = 8.dp),
        contentAlignment = Alignment.Center,
    ) {
        Text(
            text = text,
            color = resolvedContentColor,
            style = TextStyle(
                fontSize = 16.sp,
                lineHeight = 24.sp,
                fontWeight = FontWeight.Medium,
            ),
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
        )
    }
}
