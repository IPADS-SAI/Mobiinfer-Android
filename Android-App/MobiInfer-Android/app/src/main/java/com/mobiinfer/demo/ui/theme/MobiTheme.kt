package com.mobiinfer.demo.ui.theme

import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.Immutable
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp

@Immutable
data class MobiColors(
    val background: Color,
    val backgroundGrouped: Color,
    val surface: Color,
    val surfaceRaised: Color,
    val fillSelected: Color,
    val field: Color,
    val textPrimary: Color,
    val textSecondary: Color,
    val textTertiary: Color,
    val textDestructive: Color,
    val border: Color,
    val divider: Color,
    val segmentTrack: Color,
    val segmentThumb: Color,
    val segmentThumbShadow: Boolean,
    val actionBg: Color,
    val primaryBg: Color,
    val primaryText: Color,
    val progressTrack: Color,
) {
    companion object {
        val Light = MobiColors(
            background = Color(0xFFFFFFFF),
            backgroundGrouped = Color(0xFFF5F5F5),
            surface = Color(0xFFFFFFFF),
            surfaceRaised = Color(0xFFFFFFFF),
            fillSelected = Color(0xFFEDEDED),
            field = Color(0xFFF5F5F5),
            textPrimary = Color(0xFF1A1A1A),
            textSecondary = Color(0xFF525252),
            textTertiary = Color(0xFF6B6B6B),
            textDestructive = Color(0xFFD0343A),
            border = Color(0xFFDCDCDC),
            divider = Color(0xFFECECEC),
            segmentTrack = Color(0xFFECECEC),
            segmentThumb = Color(0xFFFFFFFF),
            segmentThumbShadow = true,
            actionBg = Color(0xFFF5F5F5),
            primaryBg = Color(0xFF1A1A1A),
            primaryText = Color(0xFFFFFFFF),
            progressTrack = Color(0xFFECECEC),
        )
        val Dark = MobiColors(
            background = Color(0xFF121212),
            backgroundGrouped = Color(0xFF1C1C1C),
            surface = Color(0xFF1C1C1C),
            surfaceRaised = Color(0xFF262626),
            fillSelected = Color(0xFF2A2A2A),
            field = Color(0xFF1C1C1C),
            textPrimary = Color(0xFFF2F2F2),
            textSecondary = Color(0xFFB8B8B8),
            textTertiary = Color(0xFF9C9C9C),
            textDestructive = Color(0xFFFF6369),
            border = Color(0xFF3A3A3A),
            divider = Color(0xFF262626),
            segmentTrack = Color(0xFF2A2A2A),
            segmentThumb = Color(0xFF3F3F3F),
            segmentThumbShadow = false,
            actionBg = Color(0xFF262626),
            primaryBg = Color(0xFFF2F2F2),
            primaryText = Color(0xFF1A1A1A),
            progressTrack = Color(0xFF2A2A2A),
        )
    }
}


/** Colors for controls rendered over the video surface. */
object MobiPlaybackColors {
    val VideoSurface = Color.Black
    val ScrimStart = Color.Transparent
    val Ink = Color.White
    val InkSecondary = Color(0xFFD0D0D0)
    val PressRipple = Color.White.copy(alpha = 0.14f)
    val TrackIdle = Color.White.copy(alpha = 0.28f)
    val TrackActive = Color(0xFF1E1E1E).copy(alpha = 0.72f)
    val CapsuleBorder = Color.White.copy(alpha = 0.12f)

    fun scrim(alpha: Float): Color = Color.Black.copy(alpha = alpha)
    fun inkShadow(alpha: Float): Color = Color.Black.copy(alpha = alpha)
    fun capsuleBorder(alpha: Float): Color = Color.White.copy(alpha = alpha)
}

val LocalMobiColors = staticCompositionLocalOf { MobiColors.Light }

object MobiShapes {
    val LargeRadius = 28.dp
    val Small = ContinuousCornerShape(14.dp)
    val Medium = ContinuousCornerShape(20.dp)
    val Content = ContinuousCornerShape(22.dp)
    val Card = ContinuousCornerShape(24.dp)
    val Large = ContinuousCornerShape(LargeRadius)
    val Dialog = ContinuousCornerShape(34.dp)
}

object MobiTypography {
    val Meta = TextStyle(fontSize = 11.sp, lineHeight = 16.sp)
    val Caption = TextStyle(fontSize = 12.sp, lineHeight = 16.sp)
    val Label = TextStyle(fontSize = 12.sp, lineHeight = 16.sp, fontWeight = FontWeight.Medium)
    val Body = TextStyle(fontSize = 14.sp, lineHeight = 20.sp)
    val Title = TextStyle(fontSize = 16.sp, lineHeight = 24.sp, fontWeight = FontWeight.Medium)
}

@Composable
fun MobiTheme(
    dark: Boolean = isSystemInDarkTheme(),
    content: @Composable () -> Unit,
) {
    val colors = if (dark) MobiColors.Dark else MobiColors.Light
    MaterialTheme(
        colorScheme = if (dark) {
            darkColorScheme(
                primary = colors.textPrimary,
                background = colors.background,
                surface = colors.background,
                onPrimary = colors.primaryText,
                onBackground = colors.textPrimary,
                onSurface = colors.textPrimary,
            )
        } else {
            lightColorScheme(
                primary = colors.textPrimary,
                background = colors.background,
                surface = colors.background,
                onPrimary = colors.primaryText,
                onBackground = colors.textPrimary,
                onSurface = colors.textPrimary,
            )
        },
    ) {
        CompositionLocalProvider(LocalMobiColors provides colors, content = content)
    }
}
