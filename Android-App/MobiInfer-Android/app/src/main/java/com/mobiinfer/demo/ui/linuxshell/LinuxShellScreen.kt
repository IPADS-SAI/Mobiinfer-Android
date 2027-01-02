package com.mobiinfer.demo.ui.linuxshell

import android.os.Build
import androidx.annotation.RequiresApi
import androidx.annotation.StringRes
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.interaction.collectIsFocusedAsState
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.displayCutout
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.ime
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.systemBars
import androidx.compose.foundation.layout.union
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.layout.windowInsetsPadding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.selection.toggleable
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.text.selection.LocalTextSelectionColors
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.foundation.text.selection.TextSelectionColors
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Switch
import androidx.compose.material3.SwitchDefaults
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.derivedStateOf
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.runtime.withFrameNanos
import androidx.compose.ui.Alignment
import androidx.compose.ui.ExperimentalComposeUiApi
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.colorResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.LiveRegionMode
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.clearAndSetSemantics
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.liveRegion
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.semantics.testTagsAsResourceId
import androidx.compose.ui.text.TextRange
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.input.KeyboardCapitalization
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.input.TextFieldValue
import androidx.compose.ui.text.style.TextDirection
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.mobiinfer.demo.LinuxShellCommand
import com.mobiinfer.demo.R
import com.mobiinfer.demo.ShellPhase
import com.mobiinfer.demo.ShellState
import com.mobiinfer.demo.ui.components.MobiTopBarButton
import com.mobiinfer.demo.ui.theme.LocalMobiColors
import com.mobiinfer.demo.ui.theme.MobiColors
import com.mobiinfer.demo.ui.theme.MobiShapes
import com.mobiinfer.demo.ui.theme.MobiTheme
import com.mobiinfer.demo.ui.theme.MobiTypography

/** Switch state resolved from the runtime grant and the current shell phase. */
internal data class LinuxShellSwitches(
    val enableEnabled: Boolean,
    val enableChecked: Boolean,
    val agentEnabled: Boolean,
    val agentChecked: Boolean,
    val automaticEnabled: Boolean,
    val automaticChecked: Boolean,
    @param:StringRes val hintRes: Int,
    val automatic: Boolean,
)

@RequiresApi(Build.VERSION_CODES.O)
@OptIn(ExperimentalComposeUiApi::class)
@Composable
internal fun LinuxShellScreen(
    state: ShellState,
    switches: LinuxShellSwitches,
    draft: String,
    inputError: String?,
    onDraftChange: (String) -> Unit,
    onBack: () -> Unit,
    onClear: () -> Unit,
    onEnableChange: (Boolean) -> Unit,
    onAgentChange: (Boolean) -> Unit,
    onAutomaticChange: (Boolean) -> Unit,
    onAction: () -> Unit,
) {
    val dark = isSystemInDarkTheme()
    MobiTheme(dark) {
        val colors = LocalMobiColors.current
        val errorColor = colorResource(R.color.error)
        val scrollState = rememberScrollState()
        val selectionColors = remember(colors.textPrimary) {
            TextSelectionColors(
                handleColor = colors.textPrimary,
                backgroundColor = colors.textPrimary.copy(alpha = 0.15f),
            )
        }
        val insets = WindowInsets.systemBars
            .union(WindowInsets.displayCutout)
            .union(WindowInsets.ime)
        val density = LocalDensity.current
        val imeVisible = WindowInsets.ime.getBottom(density) > 0

        val outputText = state.output.text
        val outputHint = when (state.phase) {
            ShellPhase.READY -> stringResource(R.string.linux_shell_hint)
            ShellPhase.DISABLED -> stringResource(
                if (state.installed) R.string.linux_shell_cached else R.string.linux_shell_download_hint,
            )
            ShellPhase.PREPARING -> stringResource(R.string.linux_shell_cancel_hint)
            ShellPhase.UNAVAILABLE -> stringResource(R.string.linux_shell_retry_hint)
            else -> null
        }
        val atBottom by remember { derivedStateOf { scrollState.value >= scrollState.maxValue } }
        var previousOutput by remember { mutableStateOf(outputText) }
        val outputChanged = outputText != previousOutput
        val followOutput = outputChanged && atBottom
        LaunchedEffect(outputText) {
            if (!outputChanged) return@LaunchedEffect
            previousOutput = outputText
            if (followOutput) {
                withFrameNanos { }
                scrollState.scrollTo(scrollState.maxValue)
            }
        }

        val statusText = when (state.phase) {
            ShellPhase.CHECKING -> stringResource(R.string.linux_shell_checking)
            ShellPhase.DISABLED -> stringResource(R.string.linux_shell_disabled)
            ShellPhase.DISABLING -> stringResource(R.string.linux_shell_stopping)
            ShellPhase.PREPARING -> when (val percent = state.percent) {
                null -> stringResource(R.string.linux_shell_preparing)
                100 -> stringResource(R.string.linux_shell_installing)
                else -> stringResource(R.string.linux_shell_downloading, percent)
            }
            ShellPhase.UNAVAILABLE -> stringResource(R.string.linux_shell_unavailable)
            ShellPhase.READY -> stringResource(R.string.linux_shell_ready)
            ShellPhase.RUNNING -> stringResource(R.string.linux_shell_running)
            ShellPhase.STOPPING -> stringResource(R.string.linux_shell_stopping)
            ShellPhase.STOPPED -> stringResource(R.string.linux_shell_stopped)
            ShellPhase.TIMED_OUT -> stringResource(
                R.string.linux_shell_timed_out,
                LinuxShellCommand.TIMEOUT_SECONDS,
            )
            ShellPhase.FINISHED -> stringResource(R.string.linux_shell_exit, state.exitCode ?: 0)
            ShellPhase.FAILED -> stringResource(R.string.linux_shell_failed)
        }
        val actionLabel = when (state.phase) {
            ShellPhase.RUNNING, ShellPhase.STOPPING -> R.string.linux_shell_stop
            ShellPhase.UNAVAILABLE -> R.string.linux_shell_retry
            else -> R.string.linux_shell_run
        }
        val actionEnabled = when (state.phase) {
            ShellPhase.CHECKING, ShellPhase.DISABLED, ShellPhase.DISABLING,
            ShellPhase.PREPARING, ShellPhase.STOPPING -> false
            ShellPhase.RUNNING, ShellPhase.UNAVAILABLE -> true
            else -> draft.isNotBlank()
        }
        val clearVisible = state.enabled && state.phase != ShellPhase.PREPARING
        val clearEnabled = !state.busy && state.phase != ShellPhase.READY
        val inputEnabled = state.enabled && !state.busy

        CompositionLocalProvider(LocalTextSelectionColors provides selectionColors) {
            Box(
                modifier = Modifier
                    .fillMaxSize()
                    .background(colors.background)
                    .semantics { testTagsAsResourceId = true },
            ) {
                Box(
                    modifier = Modifier
                        .fillMaxSize()
                        .windowInsetsPadding(insets),
                ) {
                    BoxWithConstraints(modifier = Modifier.fillMaxSize()) {
                        val heightDp = maxHeight
                        val showToolbar = heightDp >= 260.dp
                        val showAgentControls = !imeVisible || heightDp >= 480.dp
                        val inputLines = when {
                            heightDp < 260.dp -> 1
                            heightDp < 360.dp -> 2
                            else -> 4
                        }
                        Box(
                            modifier = Modifier.fillMaxSize(),
                            contentAlignment = Alignment.TopCenter,
                        ) {
                            Column(
                                modifier = Modifier
                                    .widthIn(max = 800.dp)
                                    .fillMaxSize(),
                            ) {
                                if (showToolbar) {
                                    LinuxShellTopBar(onBack = onBack)
                                }
                                Row(
                                    modifier = Modifier
                                        .fillMaxWidth()
                                        .padding(horizontal = 16.dp),
                                    verticalAlignment = Alignment.CenterVertically,
                                ) {
                                    if (state.busy) {
                                        CircularProgressIndicator(
                                            modifier = Modifier
                                                .size(18.dp)
                                                .shellResourceId("shell_progress")
                                                .clearAndSetSemantics { },
                                            color = colors.textPrimary,
                                            strokeWidth = 2.dp,
                                        )
                                        Spacer(Modifier.width(8.dp))
                                    }
                                    Text(
                                        text = statusText,
                                        modifier = Modifier
                                            .weight(1f)
                                            .shellResourceId("shell_status")
                                            .semantics { liveRegion = LiveRegionMode.Polite },
                                        color = colors.textPrimary,
                                        style = MobiTypography.Body.copy(fontWeight = FontWeight.Medium),
                                    )
                                    if (clearVisible) {
                                        TextButton(
                                            onClick = onClear,
                                            enabled = clearEnabled,
                                            modifier = Modifier
                                                .heightIn(min = 48.dp)
                                                .shellResourceId("shell_clear"),
                                            colors = ButtonDefaults.textButtonColors(
                                                contentColor = colors.textPrimary,
                                                disabledContentColor = colors.textTertiary,
                                            ),
                                        ) {
                                            Text(
                                                text = stringResource(R.string.linux_shell_clear),
                                                maxLines = 1,
                                            )
                                        }
                                    }
                                    Box(modifier = Modifier.padding(start = 8.dp)) {
                                        val enableDescription = stringResource(R.string.linux_shell_enable)
                                        Switch(
                                            checked = switches.enableChecked,
                                            onCheckedChange = onEnableChange,
                                            enabled = switches.enableEnabled,
                                            modifier = Modifier
                                                .shellResourceId("shell_enable")
                                                .semantics { contentDescription = enableDescription },
                                            colors = switchColors(colors),
                                        )
                                    }
                                }
                                if (showAgentControls) {
                                    Column(
                                        modifier = Modifier
                                            .fillMaxWidth()
                                            .shellResourceId("shell_agent_controls")
                                            .padding(horizontal = 16.dp)
                                            .padding(bottom = 10.dp),
                                    ) {
                                        LinuxShellSwitchRow(
                                            label = stringResource(R.string.linux_shell_agent),
                                            checked = switches.agentChecked,
                                            enabled = switches.agentEnabled,
                                            onCheckedChange = onAgentChange,
                                            modifier = Modifier.shellResourceId("shell_agent"),
                                        )
                                        LinuxShellSwitchRow(
                                            label = stringResource(R.string.linux_shell_automatic),
                                            checked = switches.automaticChecked,
                                            enabled = switches.automaticEnabled,
                                            onCheckedChange = onAutomaticChange,
                                            modifier = Modifier.shellResourceId("shell_automatic"),
                                        )
                                        Text(
                                            text = stringResource(switches.hintRes),
                                            modifier = Modifier
                                                .fillMaxWidth()
                                                .shellResourceId("shell_agent_hint")
                                                .semantics { liveRegion = LiveRegionMode.Polite },
                                            color = if (switches.automatic) {
                                                errorColor
                                            } else {
                                                colors.textSecondary
                                            },
                                            style = MobiTypography.Caption,
                                        )
                                    }
                                }
                                Box(
                                    modifier = Modifier
                                        .fillMaxWidth()
                                        .weight(1f)
                                        .padding(horizontal = 16.dp)
                                        .clip(MobiShapes.Card)
                                        .background(colors.field),
                                ) {
                                    Box(
                                        modifier = Modifier
                                            .fillMaxSize()
                                            .verticalScroll(scrollState)
                                            .shellResourceId("shell_scroll")
                                            .padding(14.dp),
                                    ) {
                                        SelectionContainer {
                                            Box(modifier = Modifier.fillMaxWidth()) {
                                                Text(
                                                    text = outputText,
                                                    modifier = Modifier
                                                        .fillMaxWidth()
                                                        .heightIn(min = 20.dp)
                                                        .shellResourceId("shell_output"),
                                                    color = colors.textPrimary,
                                                    style = outputTextStyle(colors.textPrimary),
                                                )
                                                if (outputText.isEmpty() && outputHint != null) {
                                                    Text(
                                                        text = outputHint,
                                                        modifier = Modifier.fillMaxWidth(),
                                                        color = colors.textSecondary,
                                                        style = outputTextStyle(colors.textSecondary),
                                                    )
                                                }
                                            }
                                        }
                                    }
                                }
                                if (state.output.truncated) {
                                    Text(
                                        text = stringResource(R.string.linux_shell_truncated),
                                        modifier = Modifier
                                            .fillMaxWidth()
                                            .shellResourceId("shell_truncated")
                                            .padding(horizontal = 18.dp)
                                            .padding(top = 4.dp),
                                        color = colors.textSecondary,
                                        style = MobiTypography.Caption,
                                    )
                                }
                                Text(
                                    text = stringResource(R.string.linux_shell_safety),
                                    modifier = Modifier
                                        .fillMaxWidth()
                                        .padding(horizontal = 18.dp)
                                        .padding(top = 8.dp),
                                    color = colors.textSecondary,
                                    style = MobiTypography.Caption,
                                )
                                Row(
                                    modifier = Modifier
                                        .fillMaxWidth()
                                        .padding(horizontal = 16.dp, vertical = 10.dp),
                                    verticalAlignment = Alignment.CenterVertically,
                                ) {
                                    Box(
                                        modifier = Modifier
                                            .weight(1f)
                                            .shellResourceId("shell_input_layout"),
                                    ) {
                                        LinuxShellInput(
                                            value = draft,
                                            enabled = inputEnabled,
                                            error = inputError,
                                            maxLines = inputLines,
                                            onValueChange = onDraftChange,
                                        )
                                    }
                                    Button(
                                        onClick = onAction,
                                        enabled = actionEnabled,
                                        modifier = Modifier
                                            .padding(start = 10.dp)
                                            .heightIn(min = 52.dp)
                                            .shellResourceId("shell_action"),
                                        shape = MobiShapes.Small,
                                        colors = ButtonDefaults.buttonColors(
                                            containerColor = colors.primaryBg,
                                            contentColor = colors.primaryText,
                                            disabledContainerColor = colors.actionBg,
                                            disabledContentColor = colors.textTertiary,
                                        ),
                                        contentPadding = PaddingValues(horizontal = 16.dp, vertical = 8.dp),
                                    ) {
                                        Text(
                                            text = stringResource(actionLabel),
                                            maxLines = 1,
                                        )
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun LinuxShellTopBar(
    onBack: () -> Unit,
) {
    val colors = LocalMobiColors.current
    val fontScale = LocalDensity.current.fontScale
    val showSubtitle = fontScale <= 1.15f
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .height(48.dp)
            .shellResourceId("toolbar")
            .padding(horizontal = 12.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        MobiTopBarButton(
            onClick = onBack,
            contentDescription = stringResource(R.string.linux_shell_back),
            iconRes = R.drawable.ic_back,
        )
        Column(
            modifier = Modifier
                .weight(1f)
                .padding(start = 8.dp, end = 4.dp),
        ) {
            Text(
                text = stringResource(R.string.linux_shell_title),
                color = colors.textPrimary,
                style = MobiTypography.Title,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
            )
            if (showSubtitle) {
                Text(
                    text = stringResource(R.string.linux_shell_workspace),
                    color = colors.textSecondary,
                    style = MobiTypography.Caption,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
            }
        }
    }
}

@Composable
private fun LinuxShellInput(
    value: String,
    enabled: Boolean,
    error: String?,
    maxLines: Int,
    onValueChange: (String) -> Unit,
) {
    val colors = LocalMobiColors.current
    val errorColor = colorResource(R.color.error)
    val label = stringResource(R.string.linux_shell_input)
    val interactionSource = remember { MutableInteractionSource() }
    val focused by interactionSource.collectIsFocusedAsState()
    var textFieldValue by remember {
        mutableStateOf(TextFieldValue(text = value, selection = TextRange(value.length)))
    }
    if (textFieldValue.text != value) {
        textFieldValue = TextFieldValue(text = value, selection = TextRange(value.length))
    }
    val shape = MobiShapes.Small
    val borderColor = when {
        error != null -> errorColor
        focused && enabled -> colors.textPrimary
        else -> null
    }
    val borderModifier = if (borderColor != null) {
        Modifier.border(1.5.dp, borderColor, shape)
    } else {
        Modifier
    }
    Column(modifier = Modifier.fillMaxWidth()) {
        BasicTextField(
            value = textFieldValue,
            onValueChange = {
                textFieldValue = it
                onValueChange(it.text)
            },
            enabled = enabled,
            modifier = Modifier
                .fillMaxWidth()
                .heightIn(min = 48.dp)
                .clip(shape)
                .background(colors.field)
                .then(borderModifier)
                .shellResourceId("shell_input")
                .semantics { contentDescription = label },
            textStyle = TextStyle(
                color = if (enabled) colors.textPrimary else colors.textTertiary,
                fontSize = 15.sp,
                lineHeight = 20.sp,
                fontFamily = FontFamily.Monospace,
                textDirection = TextDirection.Ltr,
            ),
            cursorBrush = SolidColor(if (enabled) colors.textPrimary else Color.Transparent),
            singleLine = false,
            maxLines = maxLines,
            keyboardOptions = KeyboardOptions(
                capitalization = KeyboardCapitalization.None,
                autoCorrectEnabled = false,
                keyboardType = KeyboardType.Text,
                imeAction = ImeAction.None,
            ),
            interactionSource = interactionSource,
            decorationBox = { innerTextField ->
                Box(
                    modifier = Modifier
                        .fillMaxWidth()
                        .heightIn(min = 48.dp)
                        .padding(horizontal = 12.dp, vertical = 10.dp),
                    contentAlignment = Alignment.CenterStart,
                ) {
                    if (value.isEmpty()) {
                        Text(
                            text = label,
                            color = colors.textTertiary,
                            style = TextStyle(fontSize = 15.sp, lineHeight = 20.sp),
                        )
                    }
                    innerTextField()
                }
            },
        )
        if (error != null) {
            Text(
                text = error,
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(start = 4.dp, top = 4.dp)
                    .semantics { liveRegion = LiveRegionMode.Polite },
                color = errorColor,
                style = MobiTypography.Caption,
            )
        }
    }
}

@Composable
private fun LinuxShellSwitchRow(
    label: String,
    checked: Boolean,
    enabled: Boolean,
    onCheckedChange: (Boolean) -> Unit,
    modifier: Modifier = Modifier,
) {
    val colors = LocalMobiColors.current
    Row(
        modifier = modifier
            .fillMaxWidth()
            .heightIn(min = 48.dp)
            .toggleable(
                value = checked,
                enabled = enabled,
                role = Role.Switch,
                onValueChange = onCheckedChange,
            ),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Text(
            text = label,
            modifier = Modifier.weight(1f),
            color = if (enabled) colors.textPrimary else colors.textTertiary,
            style = MobiTypography.Body,
        )
        Spacer(Modifier.width(12.dp))
        Switch(
            checked = checked,
            onCheckedChange = null,
            enabled = enabled,
            colors = switchColors(colors),
        )
    }
}

@Composable
private fun switchColors(colors: MobiColors) = SwitchDefaults.colors(
    checkedThumbColor = colors.primaryText,
    checkedTrackColor = colors.primaryBg,
    checkedBorderColor = colors.primaryBg,
    uncheckedThumbColor = colors.segmentThumb,
    uncheckedTrackColor = colors.segmentTrack,
    uncheckedBorderColor = colors.border,
    disabledCheckedThumbColor = colors.textTertiary,
    disabledCheckedTrackColor = colors.segmentTrack,
    disabledCheckedBorderColor = colors.segmentTrack,
    disabledUncheckedThumbColor = colors.textTertiary,
    disabledUncheckedTrackColor = colors.actionBg,
    disabledUncheckedBorderColor = colors.border,
)

private fun outputTextStyle(color: Color) = TextStyle(
    color = color,
    fontSize = 14.sp,
    lineHeight = 20.sp,
    fontFamily = FontFamily.Monospace,
    textDirection = TextDirection.Ltr,
)

@Composable
private fun Modifier.shellResourceId(id: String): Modifier =
    testTag("${LocalContext.current.packageName}:id/$id")
