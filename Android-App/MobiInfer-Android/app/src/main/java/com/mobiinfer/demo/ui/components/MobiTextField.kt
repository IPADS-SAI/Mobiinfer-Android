package com.mobiinfer.demo.ui.components

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.interaction.collectIsFocusedAsState
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.text.selection.LocalTextSelectionColors
import androidx.compose.foundation.text.selection.TextSelectionColors
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.getValue
import androidx.compose.runtime.remember
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.graphics.Shape
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.input.KeyboardCapitalization
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.mobiinfer.demo.ui.theme.LocalMobiColors
import com.mobiinfer.demo.ui.theme.MobiShapes

@Composable
fun MobiTextField(
    value: String,
    onValueChange: (String) -> Unit,
    enabled: Boolean,
    label: String,
    modifier: Modifier = Modifier,
    minHeight: Dp = 48.dp,
    shape: Shape = MobiShapes.Content,
) {
    val colors = LocalMobiColors.current
    val interactionSource = remember { MutableInteractionSource() }
    val focused by interactionSource.collectIsFocusedAsState()
    val selectionColors = remember(colors.textPrimary) {
        TextSelectionColors(
            handleColor = colors.textPrimary,
            backgroundColor = colors.textPrimary.copy(alpha = 0.15f),
        )
    }
    CompositionLocalProvider(LocalTextSelectionColors provides selectionColors) {
        BasicTextField(
            value = value,
            onValueChange = onValueChange,
            enabled = enabled,
            modifier = modifier
                .fillMaxWidth()
                .heightIn(min = minHeight)
                .background(colors.field, shape)
                .then(
                    if (focused && enabled) {
                        Modifier.border(1.5.dp, colors.textPrimary, shape)
                    } else {
                        Modifier
                    }
                )
                .semantics { contentDescription = label },
            textStyle = TextStyle(
                color = if (enabled) colors.textPrimary else colors.textTertiary,
                fontSize = 14.sp,
                lineHeight = 20.sp,
            ),
            cursorBrush = SolidColor(if (enabled) colors.textPrimary else androidx.compose.ui.graphics.Color.Transparent),
            keyboardOptions = KeyboardOptions(
                capitalization = KeyboardCapitalization.Sentences,
                keyboardType = KeyboardType.Text,
            ),
            interactionSource = interactionSource,
            singleLine = false,
            decorationBox = { innerTextField ->
                Box(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(16.dp),
                ) {
                    innerTextField()
                }
            },
        )
    }
}
