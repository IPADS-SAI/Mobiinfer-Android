package com.mobiinfer.demo.ui.components

import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.semantics.LiveRegionMode
import androidx.compose.ui.semantics.liveRegion
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.unit.sp
import com.mobiinfer.demo.ui.theme.LocalMobiColors

@Composable
fun MobiStatusText(
    text: String,
    modifier: Modifier = Modifier,
) {
    val colors = LocalMobiColors.current
    Text(
        text = text,
        modifier = modifier
            .semantics { liveRegion = LiveRegionMode.Polite },
        style = TextStyle(
            fontSize = 14.sp,
            lineHeight = 20.sp,
            fontFeatureSettings = "tnum",
        ),
        color = colors.textSecondary,
    )
}
