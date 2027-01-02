package com.mobiinfer.demo.ui.home

import androidx.annotation.StringRes
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.defaultMinSize
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.LocalTextStyle
import androidx.compose.material3.Text
import androidx.compose.material3.ripple
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.Immutable
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.shadow
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.res.colorResource
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.PlatformTextStyle
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.mobiinfer.demo.R

/**
 * Homepage top chrome (brand mark, model selector, quick new chat, settings,
 * API capsules) and the full-screen loading overlay, styled with neutral chat_*
 * color tokens.
 */

/**
 * State for the top bar row.
 *
 * @param modelName localized display name of the selected model.
 * @param titleRes R.string.app_title or R.string.app_title_text, selected by
 *   the host like updateUIForModelType() does.
 */
@Immutable
data class HomeTopBarState(
    val modelName: String,
    @param:StringRes val titleRes: Int = R.string.app_title,
)

/** Dot color state for an API status capsule, matching monitor_dot_* colors. */
enum class HomeCapsuleDotState {
    Idle,
    Serving,
    Error,
}

/**
 * Render state for one API status capsule. The host derives these values from
 * LocalApiStatusCapsule / ImageApiStatusCapsule's existing state machines.
 *
 * @param visible legacy View.VISIBLE vs View.GONE; hidden capsules take no space.
 * @param label already formatted capsule summary text.
 * @param dotState dot color used while [working] is false.
 * @param working true switches the leading dot to the 14dp primary spinner and
 *   tints the capsule background with primary_container (legacy behavior for
 *   Local API serving while resumed, and Image API busy).
 * @param actionsEnabled false disables the Copy and Stop buttons while a stop
 *   request is in flight.
 */
@Immutable
data class HomeApiCapsuleState(
    val visible: Boolean = false,
    val label: String = "",
    val dotState: HomeCapsuleDotState = HomeCapsuleDotState.Idle,
    val working: Boolean = false,
    val actionsEnabled: Boolean = true,
)

/** State consumed by [HomeTopChrome]. */
@Immutable
data class HomeTopChromeState(
    val topBar: HomeTopBarState,
    val localApiCapsule: HomeApiCapsuleState = HomeApiCapsuleState(),
    val imageApiCapsule: HomeApiCapsuleState = HomeApiCapsuleState(),
)

/**
 * All business callbacks for the top chrome. Each callback maps to the existing
 * listener in MainActivity / LocalApiStatusCapsule / ImageApiStatusCapsule.
 */
data class HomeTopChromeCallbacks(
    val onMenuClick: () -> Unit,
    val onNewChatClick: () -> Unit,
    val onModelSelectClick: () -> Unit,
    val onSettingsClick: () -> Unit,
    val onLocalApiTriggerClick: () -> Unit,
    val onLocalApiCopyClick: () -> Unit,
    val onLocalApiStopClick: () -> Unit,
    val onImageApiTriggerClick: () -> Unit,
    val onImageApiCopyClick: () -> Unit,
    val onImageApiStopClick: () -> Unit,
)

/**
 * Top bar + both status capsules stacked the same way AppBarLayout stacks the
 * Toolbar and the two capsule rows.
 *
 * Collapse behavior boundary: the legacy AppBarLayout contains a
 * CollapsingToolbarLayout with scroll|exitUntilCollapsed|snap, but that
 * CollapsingToolbarLayout contains only the pinned, ?attr/actionBarSize
 * Toolbar. Under Theme.Material3, ?attr/actionBarSize resolves to
 * m3_comp_top_app_bar_small_container_height = 64dp, so the
 * CollapsingToolbarLayout's minimum height equals its full height and
 * AppBarLayout's total scroll range is 0. The Activity's collapseAppBar()
 * (appBarLayout.setExpanded(false, true)) therefore has no visible effect
 * today, and the capsules are non-scrolling AppBarLayout children. This
 * composable renders the equivalent fixed 64dp bar and fixed capsules without
 * a collapse translation. If an expandable header is introduced later, drive
 * it from the host's scroll state as a deliberate visual change.
 */
@Composable
internal fun HomeTopChrome(
    readState: () -> HomeTopChromeState,
    callbacks: HomeTopChromeCallbacks,
    modifier: Modifier = Modifier,
) {
    val state = readState()
    val canvas = colorResource(R.color.chat_canvas)
    Column(
        modifier = modifier
            .fillMaxWidth()
            .background(canvas),
    ) {
        HomeTopBar(
            state = state.topBar,
            onMenuClick = callbacks.onMenuClick,
            onNewChatClick = callbacks.onNewChatClick,
            onModelSelectClick = callbacks.onModelSelectClick,
            onSettingsClick = callbacks.onSettingsClick,
        )
        HomeLocalApiCapsule(
            state = state.localApiCapsule,
            onTriggerClick = callbacks.onLocalApiTriggerClick,
            onCopyClick = callbacks.onLocalApiCopyClick,
            onStopClick = callbacks.onLocalApiStopClick,
        )
        HomeImageApiCapsule(
            state = state.imageApiCapsule,
            onTriggerClick = callbacks.onImageApiTriggerClick,
            onCopyClick = callbacks.onImageApiCopyClick,
            onStopClick = callbacks.onImageApiStopClick,
        )
    }
}

/**
 * Transparent MobiInfer infinity chip mark rendered at its native aspect ratio
 * (`232x114`) so it sits cleanly on both light and dark surfaces.
 */
@Composable
internal fun MobiBrandMark(
    height: Dp,
    modifier: Modifier = Modifier,
) {
    Image(
        painter = painterResource(R.drawable.ic_mobi_brand_mark),
        contentDescription = null,
        contentScale = ContentScale.Fit,
        modifier = modifier
            .height(height)
            .aspectRatio(232f / 114f),
    )
}

/**
 * Top bar: min 60dp high (grows cleanly at large font scales), chat_canvas
 * background, transparent brand mark + title and interactive model subtitle.
 */
@Composable
fun HomeTopBar(
    state: HomeTopBarState,
    onMenuClick: () -> Unit,
    onNewChatClick: () -> Unit,
    onModelSelectClick: () -> Unit,
    onSettingsClick: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val canvas = colorResource(R.color.chat_canvas)
    val textPrimary = colorResource(R.color.chat_text_primary)
    val textSecondary = colorResource(R.color.chat_text_secondary)
    val textTertiary = colorResource(R.color.chat_text_tertiary)
    val brandTitle = stringResource(state.titleRes)
    val modelName = state.modelName
    val selectModelLabel = stringResource(R.string.select_model)
    val menuDescription = stringResource(R.string.conversations)
    val settingsDescription = stringResource(R.string.model_management)
    val modelInteraction = remember { MutableInteractionSource() }

    CompositionLocalProvider(LocalTextStyle provides TextStyle.Default) {
        Row(
            modifier = modifier
                .fillMaxWidth()
                .heightIn(min = 60.dp)
                .background(canvas)
                .padding(horizontal = 4.dp, vertical = 4.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            TopBarIconButton(
                iconRes = R.drawable.ic_menu,
                contentDescription = menuDescription,
                tint = textPrimary,
                onClick = onMenuClick,
                modifier = Modifier.homeResourceId("btn_menu"),
            )
            Box(
                modifier = Modifier
                    .weight(1f)
                    .padding(horizontal = 2.dp),
                contentAlignment = Alignment.CenterStart,
            ) {
                Column(
                    modifier = Modifier
                        .defaultMinSize(minHeight = 48.dp)
                        .homeResourceId("btn_model_select")
                        .clip(RoundedCornerShape(12.dp))
                        .clickable(
                            interactionSource = modelInteraction,
                            indication = ripple(color = textPrimary.copy(alpha = 0.10f)),
                            onClickLabel = selectModelLabel,
                            role = Role.Button,
                            onClick = onModelSelectClick,
                        )
                        .padding(horizontal = 6.dp, vertical = 4.dp),
                    verticalArrangement = Arrangement.Center,
                ) {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        MobiBrandMark(height = 14.dp)
                        Spacer(Modifier.width(6.dp))
                        Text(
                            text = brandTitle,
                            color = textPrimary,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                            style = TextStyle(
                                fontSize = 15.5.sp,
                                fontWeight = FontWeight.SemiBold,
                                platformStyle = PlatformTextStyle(includeFontPadding = false),
                            ),
                        )
                    }
                    Row(
                        modifier = Modifier.padding(top = 1.dp),
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Text(
                            text = modelName.ifBlank { selectModelLabel },
                            modifier = Modifier
                                .weight(1f, fill = false)
                                .homeResourceId("tv_title_model"),
                            color = textSecondary,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                            style = TextStyle(
                                fontSize = 12.sp,
                                platformStyle = PlatformTextStyle(includeFontPadding = false),
                            ),
                        )
                        Spacer(Modifier.width(2.dp))
                        Icon(
                            painter = painterResource(R.drawable.ic_expand_more),
                            contentDescription = null,
                            tint = textTertiary,
                            modifier = Modifier.size(14.dp),
                        )
                    }
                }
            }
            Row(verticalAlignment = Alignment.CenterVertically) {
                TopBarIconButton(
                    iconRes = R.drawable.ic_add,
                    contentDescription = stringResource(R.string.new_conversation),
                    tint = textPrimary,
                    onClick = onNewChatClick,
                    iconSize = 22.dp,
                    modifier = Modifier.homeResourceId("btn_new_chat"),
                )
                TopBarIconButton(
                    iconRes = R.drawable.ic_settings,
                    contentDescription = settingsDescription,
                    tint = textPrimary,
                    onClick = onSettingsClick,
                    iconSize = 22.dp,
                    modifier = Modifier.homeResourceId("btn_model_manager"),
                )
            }
        }
    }
}

/**
 * Local API status capsule. Replaces layout_local_api_capsule and uses the
 * existing local API strings / callbacks without owning polling or dialogs.
 */
@Composable
fun HomeLocalApiCapsule(
    state: HomeApiCapsuleState,
    onTriggerClick: () -> Unit,
    onCopyClick: () -> Unit,
    onStopClick: () -> Unit,
    modifier: Modifier = Modifier,
) {
    if (!state.visible) return
    HomeApiCapsule(
        state = state,
        triggerDescription = stringResource(R.string.local_api_monitor_title),
        copyLabel = stringResource(R.string.local_api_capsule_copy),
        stopLabel = stringResource(R.string.local_api_capsule_stop),
        onTriggerClick = onTriggerClick,
        onCopyClick = onCopyClick,
        onStopClick = onStopClick,
        modifier = modifier,
    )
}

/**
 * Image Generation Local API status capsule. Replaces
 * layout_image_api_capsule and keeps its independent state/callbacks.
 */
@Composable
fun HomeImageApiCapsule(
    state: HomeApiCapsuleState,
    onTriggerClick: () -> Unit,
    onCopyClick: () -> Unit,
    onStopClick: () -> Unit,
    modifier: Modifier = Modifier,
) {
    if (!state.visible) return
    HomeApiCapsule(
        state = state,
        triggerDescription = stringResource(R.string.image_api_title),
        copyLabel = stringResource(R.string.image_api_copy_curl),
        stopLabel = stringResource(R.string.local_api_capsule_stop),
        onTriggerClick = onTriggerClick,
        onCopyClick = onCopyClick,
        onStopClick = onStopClick,
        modifier = modifier,
    )
}

/**
 * Shared capsule row matching layout_local_api_capsule / layout_image_api_capsule:
 * 12dp horizontal and 6dp bottom margins, 14dp corners, 4/2/6/2dp padding,
 * 36dp trigger and action heights, 12sp bold tnum label, 8dp status dot or
 * 14dp primary spinner, 36dp text actions (11sp) with error-colored Stop.
 */
@Composable
private fun HomeApiCapsule(
    state: HomeApiCapsuleState,
    triggerDescription: String,
    copyLabel: String,
    stopLabel: String,
    onTriggerClick: () -> Unit,
    onCopyClick: () -> Unit,
    onStopClick: () -> Unit,
    modifier: Modifier = Modifier,
) {
    if (!state.visible) return
    val normalContainer = colorResource(R.color.chat_composer_bg)
    val workingContainer = colorResource(R.color.chat_user_bubble)
    val strokeColor = colorResource(R.color.chat_composer_stroke)
    val labelColor = colorResource(R.color.chat_text_primary)
    val actionColor = colorResource(R.color.chat_text_secondary)
    val primary = colorResource(R.color.chat_text_primary)
    val error = colorResource(R.color.error)
    val idleDot = colorResource(R.color.monitor_dot_idle)
    val servingDot = colorResource(R.color.monitor_dot_serving)
    val errorDot = colorResource(R.color.monitor_dot_error)
    val containerColor = if (state.working) workingContainer else normalContainer
    val dotColor = when (state.dotState) {
        HomeCapsuleDotState.Idle -> idleDot
        HomeCapsuleDotState.Serving -> servingDot
        HomeCapsuleDotState.Error -> errorDot
    }
    val triggerInteraction = remember { MutableInteractionSource() }
    val capsuleShape = RoundedCornerShape(14.dp)

    CompositionLocalProvider(LocalTextStyle provides TextStyle.Default) {
        Box(
            modifier = modifier
                .fillMaxWidth()
                .padding(start = 12.dp, end = 12.dp, bottom = 6.dp),
        ) {
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .background(containerColor, capsuleShape)
                    .border(1.dp, strokeColor, capsuleShape)
                    .padding(start = 4.dp, top = 2.dp, end = 6.dp, bottom = 2.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Row(
                    modifier = Modifier
                        .weight(1f)
                        .heightIn(min = 36.dp)
                        .clickable(
                            interactionSource = triggerInteraction,
                            indication = ripple(color = labelColor.copy(alpha = 0.12f)),
                            role = Role.Button,
                            onClick = onTriggerClick,
                        )
                        .semantics { contentDescription = triggerDescription }
                        .padding(horizontal = 6.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    if (state.working) {
                        CircularProgressIndicator(
                            modifier = Modifier.size(14.dp),
                            color = primary,
                            strokeWidth = 2.dp,
                        )
                        Spacer(Modifier.width(7.dp))
                    } else {
                        Box(
                            modifier = Modifier
                                .size(8.dp)
                                .background(dotColor, CircleShape),
                        )
                        Spacer(Modifier.width(8.dp))
                    }
                    Text(
                        text = state.label,
                        modifier = Modifier.weight(1f),
                        color = labelColor,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                        style = TextStyle(
                            fontSize = 12.sp,
                            fontWeight = FontWeight.Bold,
                            fontFeatureSettings = "tnum",
                            platformStyle = PlatformTextStyle(includeFontPadding = true),
                        ),
                    )
                }
                CapsuleActionButton(
                    text = copyLabel,
                    color = actionColor,
                    enabled = state.actionsEnabled,
                    onClick = onCopyClick,
                )
                CapsuleActionButton(
                    text = stopLabel,
                    color = error,
                    enabled = state.actionsEnabled,
                    onClick = onStopClick,
                    rippleColor = actionColor,
                )
            }
        }
    }
}

/**
 * Compact text action matching Widget.Material3.Button.TextButton geometry
 * (36dp high, 8dp horizontal padding, zero min width/insets, pill ripple).
 * A custom Box avoids Material3's 48dp minimum interactive size enlarging the
 * 40dp capsule row.
 */
@Composable
private fun CapsuleActionButton(
    text: String,
    color: Color,
    enabled: Boolean,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
    rippleColor: Color = color,
) {
    val interactionSource = remember { MutableInteractionSource() }
    Box(
        modifier = modifier
            .height(36.dp)
            .clip(CircleShape)
            .clickable(
                interactionSource = interactionSource,
                indication = ripple(color = rippleColor.copy(alpha = 0.12f)),
                enabled = enabled,
                role = Role.Button,
                onClick = onClick,
            )
            .padding(horizontal = 8.dp),
        contentAlignment = Alignment.Center,
    ) {
        Text(
            text = text,
            color = if (enabled) color else color.copy(alpha = 0.38f),
            maxLines = 1,
            softWrap = false,
            style = TextStyle(
                fontSize = 11.sp,
                fontWeight = FontWeight.Medium,
                platformStyle = PlatformTextStyle(includeFontPadding = true),
            ),
        )
    }
}

/**
 * Legacy loading_overlay equivalent: #99000000 scrim, centered colorSurface
 * panel with 28dp padding, a 40dp spinner centered in the legacy 48dp view box
 * (40dp indicator + 4dp inset each side), 16dp gap, and a 15sp onSurface label.
 *
 * The panel is intentionally square/flat: the legacy LinearLayout used a plain
 * color background (no outline shape), so its 8dp elevation does not render a
 * rounded card shadow.
 *
 * Coverage boundary: this composable fills its parent. The host must place it
 * as the last overlay child of chat_root (full width above the 640dp content
 * column and the 304dp drawer), so it covers the top chrome, chat list and
 * input bar without covering the drawer, matching the legacy FrameLayout.
 */
@Composable
fun HomeLoadingOverlay(
    visible: Boolean,
    modifier: Modifier = Modifier,
    message: String = stringResource(R.string.status_loading),
) {
    if (!visible) return
    val surface = colorResource(R.color.chat_composer_bg)
    val stroke = colorResource(R.color.chat_composer_stroke)
    val onSurface = colorResource(R.color.chat_text_primary)
    val spinnerColor = colorResource(R.color.chat_text_primary)
    val scrimInteraction = remember { MutableInteractionSource() }
    val panelShape = RoundedCornerShape(16.dp)

    CompositionLocalProvider(LocalTextStyle provides TextStyle.Default) {
        Box(
            modifier = modifier
                .fillMaxSize()
                .background(Color(0x99000000))
                // Legacy loading_overlay is clickable/focusable so touches do
                // not reach the chat or input controls underneath.
                .clickable(
                    interactionSource = scrimInteraction,
                    indication = null,
                    onClick = {},
                ),
            contentAlignment = Alignment.Center,
        ) {
            Column(
                modifier = Modifier
                    .shadow(8.dp, panelShape)
                    .background(surface, panelShape)
                    .border(1.dp, stroke, panelShape)
                    .padding(28.dp),
                horizontalAlignment = Alignment.CenterHorizontally,
            ) {
                Box(
                    modifier = Modifier.size(48.dp),
                    contentAlignment = Alignment.Center,
                ) {
                    CircularProgressIndicator(
                        modifier = Modifier.size(36.dp),
                        color = spinnerColor,
                        strokeWidth = 3.dp,
                    )
                }
                Text(
                    text = message,
                    modifier = Modifier.padding(top = 16.dp),
                    color = onSurface,
                    style = TextStyle(
                        fontSize = 15.sp,
                        platformStyle = PlatformTextStyle(includeFontPadding = true),
                    ),
                )
            }
        }
    }
}

/** 48dp borderless icon action matching Material minimum touch targets. */
@Composable
private fun TopBarIconButton(
    iconRes: Int,
    contentDescription: String,
    tint: Color,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
    iconSize: Dp = 24.dp,
) {
    val interactionSource = remember { MutableInteractionSource() }
    Box(
        modifier = modifier
            .size(48.dp)
            .clickable(
                interactionSource = interactionSource,
                indication = ripple(bounded = false, color = tint.copy(alpha = 0.12f)),
                role = Role.Button,
                onClick = onClick,
            ),
        contentAlignment = Alignment.Center,
    ) {
        Icon(
            painter = painterResource(iconRes),
            contentDescription = contentDescription,
            tint = tint,
            modifier = Modifier.size(iconSize),
        )
    }
}
