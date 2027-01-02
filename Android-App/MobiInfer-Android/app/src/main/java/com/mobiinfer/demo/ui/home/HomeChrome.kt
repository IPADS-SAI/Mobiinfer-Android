package com.mobiinfer.demo.ui.home

import android.view.View
import android.widget.ImageView
import androidx.annotation.StringRes
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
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
import androidx.compose.ui.layout.layout
import androidx.compose.ui.res.colorResource
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.clearAndSetSemantics
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.PlatformTextStyle
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import com.mobiinfer.demo.R

/**
 * Homepage top chrome (brand, model selector, language, settings, API capsules):
 * the legacy 64dp Toolbar, the two optional API status capsules, and the
 * full-screen loading overlay.
 *
 * All colors are read from the existing color resources so the current
 * purple-blue palette (and its values-night counterparts) is preserved even
 * when these composables are hosted outside a MaterialTheme wrapper. The
 * component layer only renders state; polling, copy dialogs, stop calls,
 * model selection, language switching, drawer opening and settings navigation
 * remain in the Activity/coordinators and are injected through callbacks.
 *
 * Insets stay owned by the host: the legacy activity pads android.R.id.content
 * for system bars/IME once, so nothing here adds or consumes window insets.
 */

/**
 * State for the legacy Toolbar row.
 *
 * @param modelName localized display name of the selected model. The composable
 *   formats it with the existing R.string.model_label and
 *   R.string.select_model_named resources, matching syncSelectedModelUi().
 * @param titleRes R.string.app_title or R.string.app_title_text, selected by
 *   the host exactly like updateUIForModelType() does.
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
    val onLanguageClick: () -> Unit,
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
    val surface = colorResource(R.color.surface)
    Column(
        modifier = modifier
            .fillMaxWidth()
            .background(surface),
    ) {
        HomeTopBar(
            state = state.topBar,
            onMenuClick = callbacks.onMenuClick,
            onNewChatClick = callbacks.onNewChatClick,
            onModelSelectClick = callbacks.onModelSelectClick,
            onLanguageClick = callbacks.onLanguageClick,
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
 * Legacy Toolbar equivalent: 64dp high (?attr/actionBarSize under the app's
 * Material3 theme), colorSurface background, no elevation/shadow.
 */
@Composable
fun HomeTopBar(
    state: HomeTopBarState,
    onMenuClick: () -> Unit,
    onNewChatClick: () -> Unit,
    onModelSelectClick: () -> Unit,
    onLanguageClick: () -> Unit,
    onSettingsClick: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val surface = colorResource(R.color.surface)
    val onSurface = colorResource(R.color.on_surface)
    val onSurfaceVariant = colorResource(R.color.on_surface_variant)
    val title = stringResource(state.titleRes)
    val modelSubtitle = stringResource(R.string.model_label, state.modelName)
    val modelDescription = stringResource(R.string.select_model_named, state.modelName)
    val menuDescription = stringResource(R.string.conversations)
    val languageLabel = stringResource(R.string.language_toggle_label)
    val languageDescription = stringResource(R.string.settings_language)
    val settingsDescription = stringResource(R.string.model_management)
    val modelInteraction = remember { MutableInteractionSource() }

    // Reset MaterialTheme's bodyLarge (letterSpacing/lineHeight) so the legacy
    // TextView defaults stay in effect unless a style sets them explicitly.
    CompositionLocalProvider(LocalTextStyle provides TextStyle.Default) {
        Row(
            modifier = modifier
                .fillMaxWidth()
                .height(64.dp)
                .background(surface),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Spacer(Modifier.width(8.dp))
            TopBarIconButton(
                iconRes = R.drawable.ic_menu,
                contentDescription = menuDescription,
                tint = onSurfaceVariant,
                onClick = onMenuClick,
                modifier = Modifier.homeResourceId("btn_menu"),
            )
            Box(
                modifier = Modifier
                    .weight(1f)
                    .fillMaxHeight()
                    .padding(start = 8.dp),
                contentAlignment = Alignment.CenterStart,
            ) {
                Column(modifier = Modifier.fillMaxWidth()) {
                    Row(
                        modifier = Modifier.heightIn(min = 32.dp),
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        // @mipmap/ic_launcher is an adaptive-icon XML on API 26+;
                        // painterResource only handles VectorDrawable/raster XML,
                        // so the ImageView keeps the exact legacy rendering.
                        AndroidView(
                            factory = { context ->
                                ImageView(context).apply {
                                    scaleType = ImageView.ScaleType.CENTER_INSIDE
                                    setImageResource(R.mipmap.ic_launcher)
                                    importantForAccessibility =
                                        View.IMPORTANT_FOR_ACCESSIBILITY_NO
                                }
                            },
                            modifier = Modifier
                                .size(32.dp)
                                .clearAndSetSemantics {},
                        )
                        Spacer(Modifier.width(6.dp))
                        Text(
                            text = title,
                            color = onSurface,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                            style = TextStyle(
                                fontSize = 17.sp,
                                fontWeight = FontWeight.Bold,
                                platformStyle = PlatformTextStyle(includeFontPadding = false),
                            ),
                        )
                    }
                    Box(
                        modifier = Modifier
                            .fillMaxWidth()
                            // Legacy tv_title_model has layout_marginTop="-4dp".
                            .overlapTop(4.dp)
                            .height(24.dp)
                            .clickable(
                                interactionSource = modelInteraction,
                                indication = ripple(color = onSurfaceVariant.copy(alpha = 0.12f)),
                                role = Role.Button,
                                onClick = onModelSelectClick,
                            )
                            .semantics { contentDescription = modelDescription }
                            .padding(end = 8.dp),
                        contentAlignment = Alignment.CenterStart,
                    ) {
                        Text(
                            text = modelSubtitle,
                            color = onSurfaceVariant,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                            style = TextStyle(
                                fontSize = 11.sp,
                                platformStyle = PlatformTextStyle(includeFontPadding = false),
                            ),
                        )
                    }
                }
            }
            Row(verticalAlignment = Alignment.CenterVertically) {
                TopBarIconButton(
                    iconRes = R.drawable.ic_add,
                    contentDescription = stringResource(R.string.new_conversation),
                    tint = onSurfaceVariant,
                    onClick = onNewChatClick,
                    modifier = Modifier.homeResourceId("btn_new_chat"),
                )
                TopBarIconButton(
                    iconRes = R.drawable.ic_expand_more,
                    contentDescription = modelDescription,
                    tint = onSurfaceVariant,
                    onClick = onModelSelectClick,
                    iconSize = 16.dp,
                    modifier = Modifier.homeResourceId("btn_model_select"),
                )
                TopBarTextButton(
                    text = languageLabel,
                    description = languageDescription,
                    color = onSurfaceVariant,
                    onClick = onLanguageClick,
                )
                TopBarIconButton(
                    iconRes = R.drawable.ic_settings,
                    contentDescription = settingsDescription,
                    tint = onSurfaceVariant,
                    onClick = onSettingsClick,
                    modifier = Modifier.homeResourceId("btn_model_manager"),
                )
                // Legacy btn_model_manager has layout_marginEnd="4dp".
                Spacer(Modifier.width(4.dp))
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
    val normalContainer = colorResource(R.color.secondary_container)
    val workingContainer = colorResource(R.color.primary_container)
    val labelColor = colorResource(R.color.on_secondary_container)
    val primary = colorResource(R.color.primary)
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

    CompositionLocalProvider(LocalTextStyle provides TextStyle.Default) {
        Box(
            modifier = modifier
                .fillMaxWidth()
                .padding(start = 12.dp, end = 12.dp, bottom = 6.dp),
        ) {
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .background(containerColor, RoundedCornerShape(14.dp))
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
                    color = primary,
                    enabled = state.actionsEnabled,
                    onClick = onCopyClick,
                )
                CapsuleActionButton(
                    text = stopLabel,
                    color = error,
                    enabled = state.actionsEnabled,
                    onClick = onStopClick,
                    rippleColor = primary,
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
    val surface = colorResource(R.color.surface)
    val onSurface = colorResource(R.color.on_surface)
    val primary = colorResource(R.color.primary)
    val scrimInteraction = remember { MutableInteractionSource() }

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
                    .shadow(8.dp)
                    .background(surface)
                    .padding(28.dp),
                horizontalAlignment = Alignment.CenterHorizontally,
            ) {
                Box(
                    modifier = Modifier.size(48.dp),
                    contentAlignment = Alignment.Center,
                ) {
                    CircularProgressIndicator(
                        modifier = Modifier.size(40.dp),
                        color = primary,
                        strokeWidth = 4.dp,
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

/** 40dp borderless icon action (legacy ImageButton + selectableItemBackgroundBorderless). */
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
            .size(40.dp)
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

/** 40dp language text action (legacy TextView btn_language). */
@Composable
private fun TopBarTextButton(
    text: String,
    description: String,
    color: Color,
    onClick: () -> Unit,
) {
    val interactionSource = remember { MutableInteractionSource() }
    Box(
        modifier = Modifier
            .size(40.dp)
            .clickable(
                interactionSource = interactionSource,
                indication = ripple(bounded = false, color = color.copy(alpha = 0.12f)),
                role = Role.Button,
                onClick = onClick,
            )
            .semantics { contentDescription = description },
        contentAlignment = Alignment.Center,
    ) {
        Text(
            text = text,
            color = color,
            style = TextStyle(
                fontSize = 11.sp,
                platformStyle = PlatformTextStyle(includeFontPadding = true),
            ),
        )
    }
}

/**
 * Applies the legacy negative top margin (layout_marginTop="-4dp") between the
 * title row and the 24dp model subtitle row: the child draws 4dp higher while
 * the parent column reserves 4dp less height.
 */
private fun Modifier.overlapTop(overlap: Dp): Modifier = layout { measurable, constraints ->
    val placeable = measurable.measure(constraints)
    val overlapPx = overlap.roundToPx()
    val height = (placeable.height - overlapPx).coerceIn(constraints.minHeight, constraints.maxHeight)
    layout(placeable.width, height) {
        placeable.placeRelative(0, -overlapPx)
    }
}
