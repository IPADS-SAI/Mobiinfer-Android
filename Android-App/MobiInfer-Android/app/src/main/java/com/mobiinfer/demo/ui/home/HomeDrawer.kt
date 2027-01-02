package com.mobiinfer.demo.ui.home

import android.graphics.Bitmap
import android.graphics.BlurMaskFilter
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF
import android.view.View
import android.widget.ImageView
import androidx.compose.animation.core.FastOutSlowInEasing
import androidx.compose.animation.core.MutableTransitionState
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.rememberTransition
import androidx.compose.animation.core.tween
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.combinedClickable
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.defaultMinSize
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Checkbox
import androidx.compose.material3.CheckboxDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.Text
import androidx.compose.material3.ripple
import androidx.compose.runtime.Composable
import androidx.compose.runtime.Immutable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.layout.onGloballyPositioned
import androidx.compose.ui.layout.positionInWindow
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.res.colorResource
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.selected
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.IntRect
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.LayoutDirection
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.compose.ui.window.Popup
import androidx.compose.ui.window.PopupPositionProvider
import androidx.compose.ui.window.PopupProperties
import com.mobiinfer.demo.R
import com.mobiinfer.demo.ui.theme.LocalMobiColors
import com.mobiinfer.demo.ui.theme.MobiShapes
import com.mobiinfer.demo.ui.theme.MobiTypography
import com.mobiinfer.demo.ui.theme.clipContentTo
import kotlin.math.ceil
import kotlin.math.roundToInt

/** Width of the conversation drawer content, matching the former XML drawer. */
val HomeDrawerWidth: Dp = 304.dp

private val ConversationMenuWidth = 220.dp
private val ConversationMenuShadowPadding = 24.dp
private val ConversationMenuHorizontalPadding = 24.dp
private val ConversationMenuIconSize = 20.dp
/** Optical inset of the 24-unit icon canvas rendered into the 20dp slot. */
private val ConversationMenuIconOpticalInset = 2.5.dp
private val ConversationMenuIconTextVisualGap = 18.dp
private val ConversationMenuIconGap = ConversationMenuIconTextVisualGap - ConversationMenuIconOpticalInset
private val ConversationMenuRowMinHeight = 48.dp
private val ConversationMenuVerticalPadding = 8.dp
private val ConversationMenuAnchorGap = 4.dp
private val ConversationMenuSlideDistance = 4.dp

/** One conversation row in the drawer. Title is already display-ready. */
@Immutable
data class HomeDrawerConversationItem(
    val id: String,
    val title: String,
    val isCurrent: Boolean = false,
    val isChecked: Boolean = false,
)

/** Batch-selection control state derived by the drawer controller. */
@Immutable
data class HomeDrawerSelectionState(
    val isSelecting: Boolean = false,
    val checkedCount: Int = 0,
    val allChecked: Boolean = false,
    val selectModeEnabled: Boolean = false,
    val bulkDeleteEnabled: Boolean = false,
)

/** Active role card badge: null means the standard mode with no role selected. */
@Immutable
data class HomeDrawerRoleBadge(
    val activeRoleName: String? = null,
)

/** Whether compacting the active conversation is currently possible. */
@Immutable
data class HomeDrawerCompactContextState(
    val canCompactNow: Boolean = false,
)

/** Complete drawer state projected from the Activity and its existing controllers. */
@Immutable
data class HomeDrawerUiState(
    val conversations: List<HomeDrawerConversationItem> = emptyList(),
    val selection: HomeDrawerSelectionState = HomeDrawerSelectionState(),
    val roleBadge: HomeDrawerRoleBadge = HomeDrawerRoleBadge(),
    val compactContext: HomeDrawerCompactContextState = HomeDrawerCompactContextState(),
    val versionLabel: String = "",
)

/**
 * Drawer actions forwarded to the host. The host keeps all business rules and
 * drawer opening/closing behavior, including closing before role, compact,
 * export, update, new-chat and conversation-open actions.
 */
interface HomeDrawerCallbacks {
    fun onNewConversation()
    fun onOpenConversation(conversationId: String)
    fun onDeleteConversation(conversationId: String)
    fun onRenameConversation(conversationId: String)
    fun onToggleSelectMode()
    fun onToggleSelectAll()
    fun onBulkDelete()
    fun onToggleConversationSelection(conversationId: String)
    fun onMultiSelectConversation(conversationId: String)
    fun onOpenRolePresets()
    fun onCompactContext()
    fun onExportConversation(conversationId: String)
    fun onLanguageClick() {}
    fun onCheckForUpdates()
}

/**
 * Equivalent Compose rendering of the conversation drawer content.
 *
 * The host owns the drawer container, edge gestures, back handling and
 * open/close animation. Give this composable the drawer bounds with the
 * historical 304dp width (see [HomeDrawerWidth]); [HomeScreen]'s overlay adds
 * system-bar, display-cutout and navigation-bar safe padding around the drawer
 * content while the sheet surface stays full-bleed. Pass any extra host
 * padding through [contentPadding]; when hosting [HomeDrawer] standalone, the
 * host supplies its own safe-area padding. The composable paints its own
 * `ui_bg_grouped` background and fills the remaining height with the
 * conversation list.
 *
 * [HomeDrawerUiState] is projected from the existing controller: conversation
 * items carry the display title (`ConversationStore.displayTitle`), selection
 * fields mirror the adapter counters and enabled flags, and the version label
 * is already formatted with `version_label`. Each row shows a single-line
 * title; long-pressing a row opens the conversation actions menu. All
 * callbacks delegate to the existing host actions; the host closes the drawer
 * in the same places the former click listeners did.
 */
@Composable
fun HomeDrawer(
    state: HomeDrawerUiState,
    callbacks: HomeDrawerCallbacks,
    modifier: Modifier = Modifier,
    contentPadding: PaddingValues = PaddingValues(),
) {
    val colors = LocalMobiColors.current
    Column(
        modifier = modifier
            .fillMaxHeight()
            .width(HomeDrawerWidth)
            .background(colors.backgroundGrouped)
            .padding(contentPadding),
    ) {
        DrawerBrandHeader()
        DrawerNewConversationButton(onClick = callbacks::onNewConversation)
        DrawerSectionHeader(selection = state.selection, callbacks = callbacks)
        LazyColumn(
            modifier = Modifier
                .weight(1f)
                .fillMaxWidth(),
            contentPadding = PaddingValues(top = 2.dp, bottom = 12.dp),
        ) {
            items(
                items = state.conversations,
                key = { it.id },
            ) { item ->
                DrawerConversationRow(
                    item = item,
                    selecting = state.selection.isSelecting,
                    callbacks = callbacks,
                )
            }
        }
        Box(
            modifier = Modifier
                .fillMaxWidth()
                .height(1.dp)
                .background(colors.divider),
        )
        DrawerFooter(state = state, callbacks = callbacks)
    }
}

@Composable
private fun DrawerBrandHeader() {
    val colors = LocalMobiColors.current
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .padding(start = 18.dp, end = 18.dp, top = 18.dp, bottom = 12.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        AndroidView(
            factory = { context ->
                ImageView(context).apply {
                    scaleType = ImageView.ScaleType.CENTER_INSIDE
                    setImageResource(R.mipmap.ic_launcher)
                    importantForAccessibility = View.IMPORTANT_FOR_ACCESSIBILITY_NO
                }
            },
            modifier = Modifier.size(28.dp),
        )
        Spacer(modifier = Modifier.width(10.dp))
        Column(modifier = Modifier.weight(1f)) {
            Text(
                text = stringResource(R.string.app_name),
                color = colors.textPrimary,
                fontSize = 16.sp,
                fontWeight = FontWeight.Bold,
                fontFamily = FontFamily.SansSerif,
            )
            Text(
                text = stringResource(R.string.drawer_brand_tagline),
                modifier = Modifier.padding(top = 1.dp),
                color = colors.textSecondary,
                fontSize = 11.5.sp,
                fontFamily = FontFamily.SansSerif,
            )
        }
    }
}

@Composable
private fun DrawerNewConversationButton(onClick: () -> Unit) {
    val shape = RoundedCornerShape(12.dp)
    val primary = colorResource(R.color.primary)
    val interaction = remember { MutableInteractionSource() }
    Box(
        modifier = Modifier
            .homeResourceId("btn_drawer_new_chat")
            .fillMaxWidth()
            .padding(start = 14.dp, end = 14.dp, bottom = 10.dp)
            .height(44.dp)
            .clip(shape)
            .background(colorResource(R.color.primary_container))
            .border(1.dp, colorResource(R.color.settings_drawer_new_stroke), shape)
            .clickable(
                interactionSource = interaction,
                indication = ripple(color = primary.copy(alpha = 0.16f)),
                role = Role.Button,
                onClick = onClick,
            )
            .padding(horizontal = 24.dp),
        contentAlignment = Alignment.Center,
    ) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Icon(
                painter = painterResource(R.drawable.ic_add),
                contentDescription = null,
                tint = primary,
                modifier = Modifier.size(18.dp),
            )
            Spacer(modifier = Modifier.width(8.dp))
            Text(
                text = stringResource(R.string.new_conversation),
                color = colorResource(R.color.settings_uncensored_on_text),
                fontSize = 14.sp,
                fontWeight = FontWeight.Medium,
                fontFamily = FontFamily.SansSerif,
                letterSpacing = 0.sp,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
            )
        }
    }
}

@Composable
private fun DrawerSectionHeader(
    selection: HomeDrawerSelectionState,
    callbacks: HomeDrawerCallbacks,
) {
    val colors = LocalMobiColors.current
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .padding(horizontal = 14.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        if (selection.isSelecting) {
            DrawerTextButton(
                text = stringResource(
                    if (selection.allChecked) {
                        R.string.deselect_all_conversations
                    } else {
                        R.string.select_all_conversations
                    }
                ),
                onClick = callbacks::onToggleSelectAll,
                enabled = true,
                modifier = Modifier.weight(1f).homeResourceId("btn_conv_select_all"),
                horizontalPadding = 4.dp,
            )
            DrawerTextButton(
                text = stringResource(
                    R.string.delete_conversations_count,
                    selection.checkedCount,
                ),
                onClick = callbacks::onBulkDelete,
                enabled = selection.bulkDeleteEnabled,
                modifier = Modifier.weight(1f).homeResourceId("btn_drawer_delete"),
                horizontalPadding = 4.dp,
            )
            DrawerTextButton(
                text = stringResource(R.string.cancel),
                onClick = callbacks::onToggleSelectMode,
                enabled = selection.selectModeEnabled,
                modifier = Modifier.homeResourceId("btn_drawer_select"),
                horizontalPadding = 12.dp,
            )
        } else {
            Text(
                text = stringResource(R.string.drawer_section_recent),
                modifier = Modifier.weight(1f),
                color = colors.textTertiary,
                fontSize = 11.5.sp,
                fontWeight = FontWeight.Medium,
                fontFamily = FontFamily.SansSerif,
            )
            DrawerTextButton(
                text = stringResource(R.string.batch_delete_conversations),
                onClick = callbacks::onToggleSelectMode,
                enabled = selection.selectModeEnabled,
                modifier = Modifier.homeResourceId("btn_drawer_select"),
                horizontalPadding = 12.dp,
            )
        }
    }
}

@Composable
private fun DrawerTextButton(
    text: String,
    onClick: () -> Unit,
    enabled: Boolean,
    modifier: Modifier = Modifier,
    horizontalPadding: Dp = 12.dp,
) {
    val primary = colorResource(R.color.primary)
    val disabledColor = colorResource(R.color.on_surface).copy(alpha = 0.38f)
    val interaction = remember { MutableInteractionSource() }
    Box(
        modifier = modifier
            .defaultMinSize(minHeight = 48.dp, minWidth = 88.dp)
            .clip(CircleShape)
            .clickable(
                interactionSource = interaction,
                indication = ripple(color = primary.copy(alpha = 0.16f)),
                enabled = enabled,
                role = Role.Button,
                onClick = onClick,
            )
            .padding(horizontal = horizontalPadding, vertical = 6.dp),
        contentAlignment = Alignment.Center,
    ) {
        Text(
            text = text,
            color = if (enabled) primary else disabledColor,
            fontSize = 14.sp,
            fontWeight = FontWeight.Medium,
            fontFamily = FontFamily.SansSerif,
            letterSpacing = 0.1.sp,
            textAlign = TextAlign.Center,
        )
    }
}

@Composable
private fun DrawerConversationRow(
    item: HomeDrawerConversationItem,
    selecting: Boolean,
    callbacks: HomeDrawerCallbacks,
) {
    val colors = LocalMobiColors.current
    val shape = MobiShapes.Small
    val interaction = remember { MutableInteractionSource() }
    var rowBounds by remember(item.id) { mutableStateOf(Rect.Zero) }
    val rippleColor = colors.textPrimary.copy(alpha = 0.10f)
    var menuExpanded by remember(item.id) { mutableStateOf(false) }
    val clickModifier = if (selecting) {
        Modifier.clickable(
            interactionSource = interaction,
            indication = ripple(color = rippleColor),
            role = Role.Button,
            onClick = { callbacks.onToggleConversationSelection(item.id) },
        )
    } else {
        val actionsLabel = stringResource(R.string.drawer_conversation_actions)
        Modifier.combinedClickable(
            interactionSource = interaction,
            indication = ripple(color = rippleColor),
            role = Role.Button,
            onLongClickLabel = actionsLabel,
            onLongClick = { menuExpanded = true },
            onClick = { callbacks.onOpenConversation(item.id) },
        )
    }
    Box(
        modifier = Modifier
            .fillMaxWidth()
            .padding(horizontal = 10.dp, vertical = 2.dp),
    ) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .heightIn(min = ConversationMenuRowMinHeight)
                .onGloballyPositioned { coordinates ->
                    val position = coordinates.positionInWindow()
                    val bounds = Rect(
                        left = position.x,
                        top = position.y,
                        right = position.x + coordinates.size.width,
                        bottom = position.y + coordinates.size.height,
                    )
                    if (rowBounds != bounds) rowBounds = bounds
                }
                .background(
                    if (item.isCurrent) colors.fillSelected else Color.Transparent,
                    shape,
                )
                .clipContentTo(shape)
                .then(clickModifier)
                .semantics { selected = item.isCurrent }
                .padding(start = 12.dp, end = if (selecting) 4.dp else 12.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Text(
                text = item.title,
                modifier = Modifier.weight(1f),
                color = colors.textPrimary,
                style = MobiTypography.Body,
                fontWeight = if (item.isCurrent) FontWeight.Medium else FontWeight.Normal,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
            )
            if (selecting) {
                Checkbox(
                    checked = item.isChecked,
                    onCheckedChange = { callbacks.onToggleConversationSelection(item.id) },
                    modifier = Modifier
                        .size(48.dp)
                        .homeResourceId("cb_conv_select")
                        .semantics { contentDescription = item.title },
                    colors = CheckboxDefaults.colors(
                        checkedColor = colors.primaryBg,
                        uncheckedColor = colors.textSecondary,
                        checkmarkColor = colors.primaryText,
                    ),
                )
            }
        }
        DrawerConversationActionMenu(
            expanded = menuExpanded && !selecting,
            anchorBounds = rowBounds,
            onDismissRequest = { menuExpanded = false },
            onRename = {
                menuExpanded = false
                callbacks.onRenameConversation(item.id)
            },
            onExport = {
                menuExpanded = false
                callbacks.onExportConversation(item.id)
            },
            onMultiSelect = {
                menuExpanded = false
                callbacks.onMultiSelectConversation(item.id)
            },
            onDelete = {
                menuExpanded = false
                callbacks.onDeleteConversation(item.id)
            },
        )
    }
}

@Composable
private fun DrawerConversationActionMenu(
    expanded: Boolean,
    anchorBounds: Rect,
    onDismissRequest: () -> Unit,
    onRename: () -> Unit,
    onExport: () -> Unit,
    onMultiSelect: () -> Unit,
    onDelete: () -> Unit,
) {
    val colors = LocalMobiColors.current
    val dark = isSystemInDarkTheme()
    val density = LocalDensity.current
    val visibleState = remember { MutableTransitionState(false) }
    visibleState.targetState = expanded
    if (!visibleState.currentState && !visibleState.targetState && visibleState.isIdle) return
    val transition = rememberTransition(visibleState, label = "drawerConversationMenu")
    val progress by transition.animateFloat(
        transitionSpec = {
            if (targetState) {
                tween(durationMillis = 180, easing = FastOutSlowInEasing)
            } else {
                tween(durationMillis = 120, easing = FastOutSlowInEasing)
            }
        },
        label = "drawerConversationMenuProgress",
    ) { visible -> if (visible) 1f else 0f }
    val shadowPaddingPx = with(density) { ConversationMenuShadowPadding.roundToPx() }
    val anchorGapPx = with(density) { ConversationMenuAnchorGap.roundToPx() }
    val positionProvider = remember(anchorBounds, shadowPaddingPx, anchorGapPx) {
        ConversationMenuPositionProvider(
            rowBounds = anchorBounds,
            shadowPaddingPx = shadowPaddingPx,
            anchorGapPx = anchorGapPx,
        )
    }
    val menuLeftDp = with(density) { anchorBounds.left.coerceAtLeast(0f).toDp() }
    val rootWidth = menuLeftDp + ConversationMenuWidth + ConversationMenuShadowPadding
    val slideDistancePx = with(density) { ConversationMenuSlideDistance.toPx() }
    Popup(
        popupPositionProvider = positionProvider,
        onDismissRequest = onDismissRequest,
        properties = PopupProperties(
            focusable = true,
            dismissOnBackPress = true,
            dismissOnClickOutside = true,
        ),
    ) {
        Box(
            modifier = Modifier
                .width(rootWidth)
                .pointerInput(Unit) {
                    detectTapGestures(onTap = { onDismissRequest() })
                },
        ) {
            Column(
                modifier = Modifier
                    .padding(start = menuLeftDp)
                    .width(ConversationMenuWidth)
                    .padding(vertical = ConversationMenuShadowPadding)
                    .pointerInput(Unit) {
                        detectTapGestures(onTap = {})
                    }
                    .drawBehind {
                        if (dark) return@drawBehind
                        val shadow = DrawerConversationMenuShadow.image(
                            widthPx = size.width.roundToInt(),
                            heightPx = size.height.roundToInt(),
                            density = this.density,
                            radiusDp = MobiShapes.LargeRadius.value,
                            paddingDp = ConversationMenuShadowPadding.value,
                        )
                        val padPx = ceil(ConversationMenuShadowPadding.value * this.density).toInt()
                        drawImage(
                            image = shadow,
                            topLeft = Offset(
                                x = -padPx.toFloat(),
                                y = -padPx.toFloat() + slideDistancePx * (1f - progress),
                            ),
                            alpha = progress,
                        )
                    }
                    .graphicsLayer {
                        alpha = progress
                        translationY = slideDistancePx * (1f - progress)
                    }
                    .background(colors.surfaceRaised, MobiShapes.Large)
                    .clipContentTo(MobiShapes.Large)
                    .padding(vertical = ConversationMenuVerticalPadding),
            ) {
                DrawerConversationMenuItem(
                    iconRes = R.drawable.ic_conversation_rename,
                    text = stringResource(R.string.rename_conversation),
                    iconTint = colors.textSecondary,
                    textColor = colors.textPrimary,
                    onClick = onRename,
                )
                DrawerConversationMenuItem(
                    iconRes = R.drawable.ic_conversation_export,
                    text = stringResource(R.string.drawer_export_conversation),
                    iconTint = colors.textSecondary,
                    textColor = colors.textPrimary,
                    onClick = onExport,
                )
                DrawerConversationMenuItem(
                    iconRes = R.drawable.ic_conversation_multi_select,
                    text = stringResource(R.string.drawer_multi_select),
                    iconTint = colors.textSecondary,
                    textColor = colors.textPrimary,
                    onClick = onMultiSelect,
                )
                DrawerConversationMenuItem(
                    iconRes = R.drawable.ic_conversation_delete,
                    text = stringResource(R.string.delete),
                    iconTint = colors.textDestructive,
                    textColor = colors.textDestructive,
                    onClick = onDelete,
                )
            }
        }
    }
}

@Composable
private fun DrawerConversationMenuItem(
    iconRes: Int,
    text: String,
    iconTint: Color,
    textColor: Color,
    onClick: () -> Unit,
) {
    val colors = LocalMobiColors.current
    val interaction = remember { MutableInteractionSource() }
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .heightIn(min = ConversationMenuRowMinHeight)
            .clickable(
                interactionSource = interaction,
                indication = ripple(color = colors.textPrimary.copy(alpha = 0.10f)),
                role = Role.Button,
                onClick = onClick,
            )
            .padding(horizontal = ConversationMenuHorizontalPadding),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Icon(
            painter = painterResource(iconRes),
            contentDescription = null,
            tint = iconTint,
            modifier = Modifier.size(ConversationMenuIconSize),
        )
        Spacer(modifier = Modifier.width(ConversationMenuIconGap))
        Text(
            text = text,
            color = textColor,
            style = MobiTypography.Body,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
        )
    }
}

private class ConversationMenuPositionProvider(
    private val rowBounds: Rect,
    private val shadowPaddingPx: Int,
    private val anchorGapPx: Int,
) : PopupPositionProvider {
    override fun calculatePosition(
        anchorBounds: IntRect,
        windowSize: IntSize,
        layoutDirection: LayoutDirection,
        popupContentSize: IntSize,
    ): IntOffset {
        val menuHeightPx = popupContentSize.height - shadowPaddingPx * 2
        val belowTop = rowBounds.bottom.roundToInt() + anchorGapPx
        val aboveTop = rowBounds.top.roundToInt() - anchorGapPx - menuHeightPx
        val fitsBelow = belowTop + menuHeightPx + shadowPaddingPx <= windowSize.height
        val preferredTop = if (fitsBelow) belowTop else aboveTop
        val minTop = shadowPaddingPx
        val maxTop = (windowSize.height - menuHeightPx - shadowPaddingPx).coerceAtLeast(minTop)
        val menuTop = preferredTop.coerceIn(minTop, maxTop)
        return IntOffset(0, menuTop - shadowPaddingPx)
    }
}

private object DrawerConversationMenuShadow {
    private data class CacheKey(
        val widthPx: Int,
        val heightPx: Int,
        val density: Float,
        val radiusDp: Float,
        val paddingDp: Float,
    )

    private var key: CacheKey? = null
    private var cachedImage: ImageBitmap? = null

    fun image(
        widthPx: Int,
        heightPx: Int,
        density: Float,
        radiusDp: Float,
        paddingDp: Float,
    ): ImageBitmap {
        val newKey = CacheKey(widthPx, heightPx, density, radiusDp, paddingDp)
        cachedImage?.let { if (key == newKey) return it }
        val padPx = ceil(paddingDp * density).toInt()
        val bitmap = Bitmap.createBitmap(
            widthPx + padPx * 2,
            heightPx + padPx * 2,
            Bitmap.Config.ARGB_8888,
        )
        val canvas = Canvas(bitmap)
        val left = padPx.toFloat()
        val top = padPx.toFloat()
        val radiusPx = radiusDp * density
        drawLayer(
            canvas = canvas,
            left = left,
            top = top,
            right = left + widthPx,
            bottom = top + heightPx,
            radiusPx = radiusPx,
            offsetYDp = 4f,
            blurRadiusDp = 8f,
            alpha = 0.12f,
            density = density,
        )
        return bitmap.asImageBitmap().also {
            key = newKey
            cachedImage = it
        }
    }

    private fun drawLayer(
        canvas: Canvas,
        left: Float,
        top: Float,
        right: Float,
        bottom: Float,
        radiusPx: Float,
        offsetYDp: Float,
        blurRadiusDp: Float,
        alpha: Float,
        density: Float,
    ) {
        val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.FILL
            color = android.graphics.Color.argb((alpha * 255f).roundToInt(), 0, 0, 0)
            maskFilter = BlurMaskFilter(blurRadiusDp * density, BlurMaskFilter.Blur.NORMAL)
        }
        val path = Path().apply {
            addRoundRect(
                RectF(left, top + offsetYDp * density, right, bottom + offsetYDp * density),
                radiusPx,
                radiusPx,
                Path.Direction.CW,
            )
        }
        canvas.drawPath(path, paint)
    }
}

@Composable
private fun DrawerFooter(
    state: HomeDrawerUiState,
    callbacks: HomeDrawerCallbacks,
) {
    val colors = LocalMobiColors.current
    val activeRoleName = state.roleBadge.activeRoleName
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .padding(vertical = 6.dp),
    ) {
        DrawerFooterRow(
            iconRes = R.drawable.ic_role_card,
            title = stringResource(R.string.role_presets_entry_title),
            onClick = callbacks::onOpenRolePresets,
            iconTint = if (activeRoleName != null) {
                colorResource(R.color.primary)
            } else {
                colors.textSecondary
            },
            trailing = { DrawerRoleBadge(activeRoleName = activeRoleName) },
        )
        DrawerFooterRow(
            iconRes = R.drawable.ic_compress,
            title = stringResource(R.string.compact_context_action),
            onClick = callbacks::onCompactContext,
            rowAlpha = if (state.compactContext.canCompactNow) 1f else 0.5f,
        )
        DrawerFooterRow(
            iconRes = R.drawable.ic_web,
            title = stringResource(R.string.settings_language),
            onClick = callbacks::onLanguageClick,
            trailing = { DrawerVersionPill(label = stringResource(R.string.language_toggle_label)) },
        )
        DrawerFooterRow(
            iconRes = R.drawable.ic_update,
            title = stringResource(R.string.check_updates),
            onClick = callbacks::onCheckForUpdates,
            trailing = { DrawerVersionPill(label = state.versionLabel) },
        )
    }
}

@Composable
private fun DrawerFooterRow(
    iconRes: Int,
    title: String,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
    rowAlpha: Float = 1f,
    iconTint: Color? = null,
    trailing: (@Composable () -> Unit)? = null,
) {
    val colors = LocalMobiColors.current
    val interaction = remember { MutableInteractionSource() }
    val rippleColor = drawerRowRippleColor()
    val resolvedIconTint = iconTint ?: colors.textSecondary
    Row(
        modifier = modifier
            .fillMaxWidth()
            .padding(horizontal = 8.dp)
            .height(46.dp)
            .alpha(rowAlpha)
            .clip(RoundedCornerShape(12.dp))
            .clickable(
                interactionSource = interaction,
                indication = ripple(color = rippleColor),
                role = Role.Button,
                onClick = onClick,
            )
            .padding(horizontal = 12.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Icon(
            painter = painterResource(iconRes),
            contentDescription = null,
            tint = resolvedIconTint,
            modifier = Modifier.size(18.dp),
        )
        Spacer(modifier = Modifier.width(12.dp))
        Text(
            text = title,
            modifier = Modifier.weight(1f),
            color = colors.textPrimary,
            fontSize = 13.5.sp,
            fontWeight = FontWeight.Medium,
            fontFamily = FontFamily.SansSerif,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
        )
        trailing?.invoke()
    }
}

@Composable
private fun DrawerRoleBadge(activeRoleName: String?) {
    val colors = LocalMobiColors.current
    val active = activeRoleName != null
    val shape = RoundedCornerShape(if (active) 10.dp else 12.dp)
    val background = if (active) {
        colorResource(R.color.settings_ready_badge_bg)
    } else {
        colors.surfaceRaised
    }
    val textColor = if (active) {
        colorResource(R.color.settings_ready_badge_text)
    } else {
        colors.textSecondary
    }
    val strokeColor = colorResource(R.color.settings_ready_badge_stroke)
    Box(
        modifier = Modifier
            .padding(start = 6.dp)
            .widthIn(max = 116.dp)
            .clip(shape)
            .background(background)
            .then(
                if (active) {
                    Modifier.border(
                        width = 0.75.dp,
                        color = strokeColor,
                        shape = shape,
                    )
                } else {
                    Modifier
                }
            )
            .padding(horizontal = 8.dp, vertical = 3.dp),
    ) {
        Text(
            text = activeRoleName ?: stringResource(R.string.role_drawer_none_badge),
            color = textColor,
            fontSize = 11.sp,
            fontWeight = FontWeight.Medium,
            fontFamily = FontFamily.SansSerif,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
        )
    }
}

@Composable
private fun DrawerVersionPill(label: String) {
    val colors = LocalMobiColors.current
    Box(
        modifier = Modifier
            .clip(RoundedCornerShape(12.dp))
            .background(colors.surfaceRaised)
            .padding(horizontal = 8.dp, vertical = 3.dp),
    ) {
        Text(
            text = label,
            color = colors.textSecondary,
            fontSize = 11.sp,
            fontWeight = FontWeight.Medium,
            fontFamily = FontFamily.SansSerif,
            maxLines = 1,
            style = TextStyle(fontFeatureSettings = "tnum"),
        )
    }
}

@Composable
private fun drawerRowRippleColor(): Color =
    if (isSystemInDarkTheme()) Color(0x33FFFFFF) else Color(0x1F000000)
