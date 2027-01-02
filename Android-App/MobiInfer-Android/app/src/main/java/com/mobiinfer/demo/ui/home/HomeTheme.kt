package com.mobiinfer.demo.ui.home

import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.material3.LocalTextStyle
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.res.colorResource
import androidx.compose.ui.text.TextStyle
import com.mobiinfer.demo.R

/**
 * Homepage palette mirrored from the current XML/Material theme resources.
 * The equivalent migration keeps the existing purple-blue appearance; a
 * later design pass can introduce shared visual tokens independently.
 */
@Composable
fun HomeTheme(content: @Composable () -> Unit) {
    val dark = isSystemInDarkTheme()
    val primary = colorResource(R.color.primary)
    val onPrimary = colorResource(R.color.on_primary)
    val primaryContainer = colorResource(R.color.primary_container)
    val onPrimaryContainer = colorResource(R.color.on_primary_container)
    val secondary = colorResource(R.color.secondary)
    val onSecondary = colorResource(R.color.on_secondary)
    val secondaryContainer = colorResource(R.color.secondary_container)
    val onSecondaryContainer = colorResource(R.color.on_secondary_container)
    val tertiary = colorResource(R.color.tertiary)
    val onTertiary = colorResource(R.color.on_tertiary)
    val tertiaryContainer = colorResource(R.color.tertiary_container)
    val onTertiaryContainer = colorResource(R.color.on_tertiary_container)
    val background = colorResource(R.color.background)
    val surface = colorResource(R.color.surface)
    val onSurface = colorResource(R.color.on_surface)
    val surfaceVariant = colorResource(R.color.surface_variant)
    val onSurfaceVariant = colorResource(R.color.on_surface_variant)
    val outline = colorResource(R.color.outline)
    val outlineVariant = colorResource(R.color.outline_variant)
    val error = colorResource(R.color.error)
    val onError = colorResource(R.color.on_error)
    val errorContainer = colorResource(R.color.error_container)
    val onErrorContainer = colorResource(R.color.on_error_container)
    val inverseSurface = colorResource(R.color.surface_inverse)
    val inverseOnSurface = colorResource(R.color.on_surface_inverse)
    val lowest = colorResource(R.color.surface_container_lowest)
    val low = colorResource(R.color.surface_container_low)
    val container = colorResource(R.color.surface_container)
    val high = colorResource(R.color.surface_container_high)
    val highest = colorResource(R.color.surface_container_highest)

    val colorScheme = if (dark) {
        darkColorScheme(
            primary = primary,
            onPrimary = onPrimary,
            primaryContainer = primaryContainer,
            onPrimaryContainer = onPrimaryContainer,
            inversePrimary = primary,
            secondary = secondary,
            onSecondary = onSecondary,
            secondaryContainer = secondaryContainer,
            onSecondaryContainer = onSecondaryContainer,
            tertiary = tertiary,
            onTertiary = onTertiary,
            tertiaryContainer = tertiaryContainer,
            onTertiaryContainer = onTertiaryContainer,
            background = background,
            onBackground = onSurface,
            surface = surface,
            onSurface = onSurface,
            surfaceVariant = surfaceVariant,
            onSurfaceVariant = onSurfaceVariant,
            surfaceTint = primary,
            inverseSurface = inverseSurface,
            inverseOnSurface = inverseOnSurface,
            error = error,
            onError = onError,
            errorContainer = errorContainer,
            onErrorContainer = onErrorContainer,
            outline = outline,
            outlineVariant = outlineVariant,
            scrim = Color.Black,
            surfaceBright = surface,
            surfaceDim = background,
            surfaceContainerLowest = lowest,
            surfaceContainerLow = low,
            surfaceContainer = container,
            surfaceContainerHigh = high,
            surfaceContainerHighest = highest,
        )
    } else {
        lightColorScheme(
            primary = primary,
            onPrimary = onPrimary,
            primaryContainer = primaryContainer,
            onPrimaryContainer = onPrimaryContainer,
            inversePrimary = primary,
            secondary = secondary,
            onSecondary = onSecondary,
            secondaryContainer = secondaryContainer,
            onSecondaryContainer = onSecondaryContainer,
            tertiary = tertiary,
            onTertiary = onTertiary,
            tertiaryContainer = tertiaryContainer,
            onTertiaryContainer = onTertiaryContainer,
            background = background,
            onBackground = onSurface,
            surface = surface,
            onSurface = onSurface,
            surfaceVariant = surfaceVariant,
            onSurfaceVariant = onSurfaceVariant,
            surfaceTint = primary,
            inverseSurface = inverseSurface,
            inverseOnSurface = inverseOnSurface,
            error = error,
            onError = onError,
            errorContainer = errorContainer,
            onErrorContainer = onErrorContainer,
            outline = outline,
            outlineVariant = outlineVariant,
            scrim = Color.Black,
            surfaceBright = surface,
            surfaceDim = background,
            surfaceContainerLowest = lowest,
            surfaceContainerLow = low,
            surfaceContainer = container,
            surfaceContainerHigh = high,
            surfaceContainerHighest = highest,
        )
    }
    MaterialTheme(colorScheme = colorScheme) {
        CompositionLocalProvider(LocalTextStyle provides TextStyle.Default) {
            content()
        }
    }
}
