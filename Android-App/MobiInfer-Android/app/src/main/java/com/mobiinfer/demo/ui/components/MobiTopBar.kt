package com.mobiinfer.demo.ui.components

import androidx.compose.foundation.clickable
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.RowScope
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.material3.Icon
import androidx.compose.material3.Text
import androidx.compose.material3.ripple
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.mobiinfer.demo.R
import com.mobiinfer.demo.ui.theme.LocalMobiColors
import com.mobiinfer.demo.ui.theme.MobiTypography

/**
 * Shared 48dp top bar.
 *
 * Geometry follows the inner page skeleton: 12dp row padding, 48dp circular
 * touch target with a 24dp icon, and a centered 40dp visual circle reserved
 * for a future filled variant. Title starts 8dp after the back slot (68dp on
 * screen). Right actions are 48dp slots laid out inward from the right edge.
 */
@Composable
fun MobiTopBar(
    title: String,
    onBack: (() -> Unit)?,
    backContentDescription: String,
    modifier: Modifier = Modifier,
    actions: @Composable RowScope.() -> Unit = {},
) {
    val colors = LocalMobiColors.current
    Row(
        modifier = modifier
            .fillMaxWidth()
            .height(48.dp)
            .padding(horizontal = 12.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        if (onBack != null) {
            MobiTopBarButton(
                onClick = onBack,
                contentDescription = backContentDescription,
                iconRes = R.drawable.ic_back,
            )
        }
        Text(
            text = title,
            modifier = Modifier
                .weight(1f)
                .padding(start = 8.dp, end = 4.dp),
            color = colors.textPrimary,
            style = MobiTypography.Title,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
        )
        Row(
            verticalAlignment = Alignment.CenterVertically,
            content = actions,
        )
    }
}

@Composable
fun MobiTopBarButton(
    onClick: () -> Unit,
    contentDescription: String,
    iconRes: Int,
    modifier: Modifier = Modifier,
    enabled: Boolean = true,
) {
    val colors = LocalMobiColors.current
    val interactionSource = remember { MutableInteractionSource() }
    Box(
        modifier = modifier
            .size(48.dp)
            .clip(CircleShape)
            .clickable(
                interactionSource = interactionSource,
                indication = ripple(color = colors.textPrimary.copy(alpha = 0.10f)),
                enabled = enabled,
                role = Role.Button,
                onClick = onClick,
            ),
        contentAlignment = Alignment.Center,
    ) {
        Icon(
            painter = painterResource(iconRes),
            contentDescription = contentDescription,
            tint = colors.textPrimary,
            modifier = Modifier.size(24.dp),
        )
    }
}
