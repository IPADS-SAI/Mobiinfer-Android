package com.mobiinfer.demo.ui.home

import android.graphics.Bitmap
import android.graphics.BlurMaskFilter
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Path
import android.graphics.PorterDuff
import android.graphics.PorterDuffXfermode
import android.graphics.RectF
import android.view.View
import android.widget.ImageView
import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.SpringSpec
import androidx.compose.animation.core.animate
import androidx.compose.animation.core.spring
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.defaultMinSize
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.LazyListState
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Checkbox
import androidx.compose.material3.CheckboxDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.Text
import androidx.compose.material3.ripple
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.Immutable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.Stable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.ui.graphics.drawscope.translate
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.runtime.snapshotFlow
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.geometry.RoundRect
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.FilterQuality
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.Path as ComposePath
import androidx.compose.ui.graphics.PathFillType
import androidx.compose.ui.graphics.TransformOrigin
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.graphics.lerp
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.input.pointer.AwaitPointerEventScope
import androidx.compose.ui.input.pointer.PointerEventPass
import androidx.compose.ui.input.pointer.PointerId
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.layout.onGloballyPositioned
import androidx.compose.ui.layout.positionInWindow
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.platform.LocalWindowInfo
import androidx.compose.ui.res.colorResource
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.clearAndSetSemantics
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.onClick
import androidx.compose.ui.semantics.onLongClick
import androidx.compose.ui.semantics.role
import androidx.compose.ui.semantics.selected
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import com.mobiinfer.demo.R
import com.mobiinfer.demo.ui.theme.LocalMobiColors
import com.mobiinfer.demo.ui.theme.MobiColors
import com.mobiinfer.demo.ui.theme.MobiShapes
import com.mobiinfer.demo.ui.theme.MobiTypography
import com.mobiinfer.demo.ui.theme.clipContentTo
import com.mobiinfer.demo.ui.theme.smoothCornerPath
import com.mobiinfer.demo.ui.theme.toPath
import kotlin.math.ceil
import kotlin.math.roundToInt
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.launch

/** Width of the conversation drawer content, matching the former XML drawer. */
val HomeDrawerWidth: Dp = 304.dp

private val ConversationMenuWidth = 220.dp
private val ConversationMenuShadowPadding = 24.dp
private val ConversationMenuHorizontalPadding = 24.dp
private val ConversationMenuPressInset = 8.dp
private val ConversationMenuHighlightCorner = 20.dp
private val ConversationMenuHighlightDark = Color(0xFF3A3A3A)
private val ConversationMenuIconSize = 20.dp
/** Optical inset of the 24-unit icon canvas rendered into the 20dp slot. */
private val ConversationMenuIconOpticalInset = 2.5.dp
private val ConversationMenuIconTextVisualGap = 18.dp
private val ConversationMenuIconGap = ConversationMenuIconTextVisualGap - ConversationMenuIconOpticalInset
private val ConversationMenuRowMinHeight = 48.dp
private val ConversationMenuVerticalPadding = 8.dp
private val ConversationMenuAnchorGap = 4.dp
private val ConversationRowMenuButtonSize = 48.dp
/** Resting corner radius matching MobiShapes.Small; lifted rows interpolate to a capsule. */
private val ConversationRowRestRadius = 14.dp
private const val ConversationRowLongPressMillis = 500L
private const val ConversationRowPressedScale = 1.05f
private const val ConversationRowLiftedScale = 1.085f
private const val ConversationRowLiftedShiftDp = 23.3f
private const val ConversationRowShadowStageOne = 1f
private const val ConversationRowShadowStageTwo = 1.10f
internal const val ConversationMenuScrimAlphaLight = 0.12f
internal const val ConversationMenuScrimAlphaDark = 0.26f
internal const val ConversationMenuScaleClosed = 0.8f
internal const val ConversationMenuScaleOpen = 1f
internal const val ConversationMenuScaleOpenDamping = 0.75f
internal const val ConversationMenuScaleOpenStiffness = 3000f
internal const val ConversationMenuResizeDamping = 1f
internal const val ConversationMenuResizeStiffness = 10000f
internal const val ConversationMenuMotionOpenDamping = 0.9f
internal const val ConversationMenuMotionOpenStiffness = 2600f

private val ConversationRowPressSpring = spring<Float>(
    dampingRatio = 0.98f,
    stiffness = 77f,
)
private val ConversationRowLiftSpring = spring<Float>(
    dampingRatio = 0.80f,
    stiffness = 361f,
)
private val ConversationMenuHighlightSpring = spring<Float>(
    dampingRatio = 0.90f,
    stiffness = 1600f,
)
private val ConversationMenuHighlightAppearSpring = spring<Float>(
    dampingRatio = 1f,
    stiffness = 390f,
)
private val ConversationMenuHighlightFadeOutSpring = spring<Float>(
    dampingRatio = 0.95f,
    stiffness = 500f,
)
private val ConversationRowShadowGrowSpring = spring<Float>(
    dampingRatio = 1f,
    stiffness = 324f,
)
private val ConversationMenuScaleOpenSpring = spring<Float>(
    dampingRatio = ConversationMenuScaleOpenDamping,
    stiffness = ConversationMenuScaleOpenStiffness,
)
private val ConversationMenuCloseSpring = spring<Float>(
    dampingRatio = ConversationMenuResizeDamping,
    stiffness = ConversationMenuResizeStiffness,
)
private val ConversationMenuAlphaSpring = spring<Float>(
    dampingRatio = 1f,
    stiffness = ConversationMenuResizeStiffness,
)
private val ConversationMenuScrimOpenSpring = spring<Float>(
    dampingRatio = ConversationMenuMotionOpenDamping,
    stiffness = ConversationMenuMotionOpenStiffness,
)

private const val LiftShadowPaddingDp = 40f
private const val LiftShadowNearAlpha = 0.22f
private const val LiftShadowNearSigmaDp = 3.8f
private const val LiftShadowFarAlpha = 0.21f
private const val LiftShadowFarSigmaDp = 18.3f
private const val LiftShadowOffsetYDp = 1f
private const val BlurMaskRadiusToSigmaFactor = 0.57735f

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
    val bulkExportEnabled: Boolean = false,
    val isExporting: Boolean = false,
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
    fun onBulkExport()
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
 * title; long-pressing a row opens the conversation actions menu, and the
 * current conversation shows an ellipsis menu button beside its title. All callbacks
 * delegate to the existing host actions; the host closes the drawer in the
 * same places the former click listeners did.
 */
@Composable
fun HomeDrawer(
    state: HomeDrawerUiState,
    callbacks: HomeDrawerCallbacks,
    menuController: HomeDrawerMenuController,
    modifier: Modifier = Modifier,
    contentPadding: PaddingValues = PaddingValues(),
    listState: LazyListState = rememberLazyListState(),
) {
    val colors = LocalMobiColors.current
    LaunchedEffect(listState, menuController) {
        snapshotFlow { listState.isScrollInProgress }.collect { scrolling ->
            if (scrolling) {
                menuController.cancelAllForScroll()
            }
        }
    }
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
            state = listState,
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
                    controller = menuController,
                    listState = listState,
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
    if (selection.isSelecting) {
        val stackHeader = LocalDensity.current.fontScale > 1.1f
        val selectAllText = stringResource(
            if (selection.allChecked) {
                R.string.deselect_all_conversations
            } else {
                R.string.select_all_conversations
            }
        )
        val selectedCountText = stringResource(
            R.string.selected_conversations_count,
            selection.checkedCount,
        )
        if (stackHeader) {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 14.dp),
            ) {
                DrawerTextButton(
                    text = selectAllText,
                    onClick = callbacks::onToggleSelectAll,
                    enabled = true,
                    modifier = Modifier.fillMaxWidth().homeResourceId("btn_conv_select_all"),
                    horizontalPadding = 0.dp,
                    minWidth = 0.dp,
                )
                DrawerSelectedCount(
                    text = selectedCountText,
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(vertical = 2.dp),
                )
                DrawerTextButton(
                    text = stringResource(R.string.cancel),
                    onClick = callbacks::onToggleSelectMode,
                    enabled = selection.selectModeEnabled,
                    modifier = Modifier.fillMaxWidth().homeResourceId("btn_drawer_select"),
                    horizontalPadding = 8.dp,
                    minWidth = 0.dp,
                )
            }
        } else {
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 14.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                DrawerTextButton(
                    text = selectAllText,
                    onClick = callbacks::onToggleSelectAll,
                    enabled = true,
                    modifier = Modifier.weight(1.3f).homeResourceId("btn_conv_select_all"),
                    horizontalPadding = 0.dp,
                    minWidth = 0.dp,
                )
                DrawerSelectedCount(
                    text = selectedCountText,
                    modifier = Modifier.weight(1f),
                )
                DrawerTextButton(
                    text = stringResource(R.string.cancel),
                    onClick = callbacks::onToggleSelectMode,
                    enabled = selection.selectModeEnabled,
                    modifier = Modifier.homeResourceId("btn_drawer_select"),
                    horizontalPadding = 8.dp,
                    minWidth = 48.dp,
                )
            }
        }
    } else {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 14.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Text(
                text = stringResource(R.string.drawer_section_recent),
                modifier = Modifier.weight(1f),
                color = colors.textTertiary,
                fontSize = 11.5.sp,
                fontWeight = FontWeight.Medium,
                fontFamily = FontFamily.SansSerif,
            )
            DrawerTextButton(
                text = stringResource(R.string.batch_select_conversations),
                onClick = callbacks::onToggleSelectMode,
                enabled = selection.selectModeEnabled,
                modifier = Modifier.homeResourceId("btn_drawer_select"),
                horizontalPadding = 12.dp,
            )
        }
    }
}

@Composable
private fun DrawerSelectedCount(
    text: String,
    modifier: Modifier = Modifier,
) {
    Text(
        text = text,
        modifier = modifier,
        color = LocalMobiColors.current.textPrimary,
        style = MobiTypography.Body,
        fontWeight = FontWeight.Medium,
        fontFamily = FontFamily.SansSerif,
        textAlign = TextAlign.Center,
        maxLines = 2,
        overflow = TextOverflow.Ellipsis,
    )
}

@Composable
private fun DrawerTextButton(
    text: String,
    onClick: () -> Unit,
    enabled: Boolean,
    modifier: Modifier = Modifier,
    horizontalPadding: Dp = 12.dp,
    minWidth: Dp = 88.dp,
) {
    val colors = LocalMobiColors.current
    val interaction = remember { MutableInteractionSource() }
    Box(
        modifier = modifier
            .defaultMinSize(minHeight = 48.dp, minWidth = minWidth)
            .clip(CircleShape)
            .clickable(
                interactionSource = interaction,
                indication = ripple(color = colors.textPrimary.copy(alpha = 0.10f)),
                enabled = enabled,
                role = Role.Button,
                onClick = onClick,
            )
            .padding(horizontal = horizontalPadding, vertical = 6.dp),
        contentAlignment = Alignment.Center,
    ) {
        Text(
            text = text,
            color = if (enabled) colors.textPrimary else colors.textTertiary,
            fontSize = 14.sp,
            fontWeight = FontWeight.Medium,
            fontFamily = FontFamily.SansSerif,
            letterSpacing = 0.1.sp,
            textAlign = TextAlign.Center,
            maxLines = 2,
            overflow = TextOverflow.Ellipsis,
        )
    }
}

/** Per-pointer row lift state. Each pressed row owns its own springs and geometry. */
@Stable
class DrawerRowLiftSession internal constructor(
    val itemId: String,
    parentScope: CoroutineScope,
    private val onFinished: (DrawerRowLiftSession) -> Unit,
) {
    private val job = Job(parentScope.coroutineContext[Job])
    private val scope = CoroutineScope(parentScope.coroutineContext + job)

    internal val liveState = mutableStateOf(true)
    internal val pointerIdState = mutableStateOf<PointerId?>(null)
    internal val boundsState = mutableStateOf(Rect.Zero)
    internal val rowScale = Animatable(1f)
    internal val rowShiftDp = Animatable(0f)
    internal val shadowProgress = Animatable(0f)
    internal val cornerProgress = Animatable(0f)
    internal val surfacePresence = Animatable(0f)
    internal val menuOwnedState = mutableStateOf(false)
    private var motionToken = 0

    internal val isLive: Boolean get() = liveState.value

    internal fun ownsPointer(pointerId: PointerId): Boolean =
        liveState.value && pointerIdState.value == pointerId

    internal fun startPress(pointerId: PointerId, bounds: Rect) {
        if (!liveState.value) return
        motionToken++
        pointerIdState.value = pointerId
        if (bounds.width > 0f && bounds.height > 0f) {
            boundsState.value = bounds
        }
        scope.launch { rowScale.animateTo(ConversationRowPressedScale, ConversationRowPressSpring) }
        scope.launch { shadowProgress.animateTo(ConversationRowShadowStageOne, ConversationRowShadowGrowSpring) }
        scope.launch { rowShiftDp.animateTo(0f, ConversationRowLiftSpring) }
        scope.launch { cornerProgress.animateTo(1f, ConversationRowPressSpring) }
        scope.launch { surfacePresence.animateTo(1f, ConversationRowLiftSpring) }
    }

    internal fun liftForMenu(bounds: Rect) {
        if (!liveState.value) return
        motionToken++
        menuOwnedState.value = true
        if (bounds.width > 0f && bounds.height > 0f) {
            boundsState.value = bounds
        }
        scope.launch { rowScale.animateTo(ConversationRowLiftedScale, ConversationRowLiftSpring) }
        scope.launch { rowShiftDp.animateTo(ConversationRowLiftedShiftDp, ConversationRowLiftSpring) }
        scope.launch { shadowProgress.animateTo(ConversationRowShadowStageTwo, ConversationRowLiftSpring) }
        scope.launch { cornerProgress.animateTo(1f, ConversationRowLiftSpring) }
        scope.launch { surfacePresence.animateTo(1f, ConversationRowLiftSpring) }
    }

    internal fun closeToRest() {
        if (!liveState.value) return
        val token = ++motionToken
        menuOwnedState.value = false
        pointerIdState.value = null
        scope.launch {
            coroutineScope {
                launch { rowScale.animateTo(1f, ConversationRowLiftSpring) }
                launch { rowShiftDp.animateTo(0f, ConversationRowLiftSpring) }
                launch { shadowProgress.animateTo(0f, ConversationRowLiftSpring) }
                launch { cornerProgress.animateTo(0f, ConversationRowLiftSpring) }
                launch { surfacePresence.animateTo(0f, ConversationRowLiftSpring) }
            }
            if (token == motionToken && liveState.value) {
                liveState.value = false
                onFinished(this@DrawerRowLiftSession)
                job.cancel()
            }
        }
    }

    internal fun invalidate() {
        if (!liveState.value) return
        motionToken++
        liveState.value = false
        pointerIdState.value = null
        menuOwnedState.value = false
        job.cancel()
    }
}

/** Coordinates the independent per-finger row sessions and the single shared menu overlay. */
@Stable
class HomeDrawerMenuController internal constructor(
    private val scope: CoroutineScope,
) {
    private val sessions = LinkedHashMap<String, DrawerRowLiftSession>()
    internal val activeSessionsState = mutableStateOf<Map<String, DrawerRowLiftSession>>(emptyMap())
    internal val menuOwnerState = mutableStateOf<DrawerRowLiftSession?>(null)
    internal val menuInteractiveState = mutableStateOf(false)
    internal val menuScale = Animatable(ConversationMenuScaleClosed)
    internal val menuAlpha = Animatable(0f)
    internal val scrimProgress = Animatable(0f)
    private var menuGeneration = 0

    internal fun pressSession(
        itemId: String,
        bounds: Rect,
        pointerId: PointerId,
    ): DrawerRowLiftSession {
        if (menuOwnerState.value != null && !menuInteractiveState.value) {
            clearMenuVisual()
        }
        val existing = sessions[itemId]
        if (existing != null && existing.isLive) {
            if (menuInteractiveState.value && existing === menuOwnerState.value) {
                return existing
            }
            val ownerPointer = existing.pointerIdState.value
            if (ownerPointer != null && ownerPointer != pointerId) {
                return existing
            }
            existing.startPress(pointerId, bounds)
            return existing
        }
        val session = DrawerRowLiftSession(itemId, scope) { finished ->
            removeSession(finished)
        }
        sessions[itemId] = session
        activeSessionsState.value = sessions.toMap()
        session.startPress(pointerId, bounds)
        return session
    }

    internal fun requestMenu(session: DrawerRowLiftSession, bounds: Rect): Boolean {
        if (!session.isLive) return false
        if (sessions[session.itemId] !== session) return false
        if (menuInteractiveState.value) return false
        val previousOwner = menuOwnerState.value
        if (previousOwner != null && previousOwner !== session) {
            menuGeneration++
            previousOwner.menuOwnedState.value = false
        }
        menuOwnerState.value = session
        menuInteractiveState.value = true
        menuGeneration++
        session.liftForMenu(bounds)
        scope.launch { menuScale.animateTo(ConversationMenuScaleOpen, ConversationMenuScaleOpenSpring) }
        scope.launch { menuAlpha.animateTo(1f, ConversationMenuAlphaSpring) }
        scope.launch { scrimProgress.animateTo(1f, ConversationMenuScrimOpenSpring) }
        return true
    }

    internal fun releaseSession(session: DrawerRowLiftSession) {
        if (!session.isLive) return
        if (sessions[session.itemId] !== session) return
        if (menuInteractiveState.value && session === menuOwnerState.value) return
        session.closeToRest()
    }

    internal fun dismissMenu() {
        val owner = menuOwnerState.value
        if (owner == null && !menuInteractiveState.value) return
        val generation = ++menuGeneration
        menuInteractiveState.value = false
        if (owner != null) {
            owner.menuOwnedState.value = false
            owner.closeToRest()
        }
        scope.launch {
            coroutineScope {
                launch { menuScale.animateTo(ConversationMenuScaleClosed, ConversationMenuCloseSpring) }
                launch { menuAlpha.animateTo(0f, ConversationMenuCloseSpring) }
                launch { scrimProgress.animateTo(0f, ConversationMenuCloseSpring) }
            }
            if (generation == menuGeneration) {
                menuOwnerState.value = null
            }
        }
    }

    private fun clearMenuVisual() {
        menuGeneration++
        menuInteractiveState.value = false
        menuOwnerState.value = null
        scope.launch(start = CoroutineStart.UNDISPATCHED) {
            menuScale.snapTo(ConversationMenuScaleClosed)
        }
        scope.launch(start = CoroutineStart.UNDISPATCHED) { menuAlpha.snapTo(0f) }
        scope.launch(start = CoroutineStart.UNDISPATCHED) { scrimProgress.snapTo(0f) }
    }

    internal fun cancelAllForPageTransition() {
        hardCancelAll()
    }

    /** Cancels every active lift immediately when the list takes over scrolling. */
    internal fun cancelAllForScroll() {
        hardCancelAll()
    }

    private fun hardCancelAll() {
        menuGeneration++
        menuInteractiveState.value = false
        menuOwnerState.value = null
        scope.launch(start = CoroutineStart.UNDISPATCHED) {
            menuScale.snapTo(ConversationMenuScaleClosed)
        }
        scope.launch(start = CoroutineStart.UNDISPATCHED) { menuAlpha.snapTo(0f) }
        scope.launch(start = CoroutineStart.UNDISPATCHED) { scrimProgress.snapTo(0f) }
        val current = sessions.values.toList()
        sessions.clear()
        activeSessionsState.value = emptyMap()
        current.forEach { it.invalidate() }
    }

    private fun removeSession(session: DrawerRowLiftSession) {
        if (sessions[session.itemId] === session) {
            sessions.remove(session.itemId)
            activeSessionsState.value = sessions.toMap()
        }
    }

    internal fun prewarmLiftShadow(widthPx: Int, heightPx: Int, density: Float) {
        DrawerConversationLiftShadow.prewarm(widthPx, heightPx, density, scope)
    }
}

private sealed interface RowPressOutcome {
    data class Released(val position: Offset, val consumed: Boolean) : RowPressOutcome
    data object Cancelled : RowPressOutcome
    data object ScrollCancelled : RowPressOutcome
}

private object DrawerLiftShapePaths {
    private data class Key(
        val widthPx: Int,
        val heightPx: Int,
        val radiusHalfPx: Int,
    )

    private val cache = LinkedHashMap<Key, ComposePath>(64, 0.75f, true)

    fun path(width: Float, height: Float, radiusPx: Float): ComposePath {
        val widthPx = width.roundToInt().coerceAtLeast(1)
        val heightPx = height.roundToInt().coerceAtLeast(1)
        val radiusHalfPx = (radiusPx * 2f).roundToInt()
        val key = Key(widthPx, heightPx, radiusHalfPx)
        cache[key]?.let { return it }
        val path = smoothCornerPath(
            left = 0f,
            top = 0f,
            right = widthPx.toFloat(),
            bottom = heightPx.toFloat(),
            radiusPx = radiusHalfPx / 2f,
        )
        cache[key] = path
        if (cache.size > 64) {
            cache.remove(cache.keys.first())
        }
        return path
    }
}

private suspend fun AwaitPointerEventScope.drainPointer(pointerId: PointerId) {
    while (true) {
        val event = awaitPointerEvent()
        val change = event.changes.firstOrNull { it.id == pointerId } ?: break
        change.consume()
        if (!change.pressed) break
    }
}

@Composable
private fun DrawerConversationRow(
    item: HomeDrawerConversationItem,
    selecting: Boolean,
    callbacks: HomeDrawerCallbacks,
    controller: HomeDrawerMenuController,
    listState: LazyListState,
) {
    val colors = LocalMobiColors.current
    val darkTheme = isSystemInDarkTheme()
    val interaction = remember { MutableInteractionSource() }
    var rowBounds by remember(item.id) { mutableStateOf(Rect.Zero) }
    val haptic = LocalHapticFeedback.current
    val localDensity = LocalDensity.current
    val rippleColor = colors.textPrimary.copy(alpha = 0.10f)
    val showMenuButton = item.isCurrent && !selecting
    val actionsLabel = stringResource(R.string.drawer_conversation_actions)
    val gestureModifier = if (selecting) {
        Modifier.clickable(
            interactionSource = interaction,
            indication = ripple(color = rippleColor),
            role = Role.Button,
            onClick = { callbacks.onToggleConversationSelection(item.id) },
        )
    } else {
        Modifier.pointerInput(item.id, showMenuButton, controller, listState) {
            val rowWidth = size.width.toFloat()
            val rowHeight = size.height.toFloat()
            val menuButtonPx = ConversationRowMenuButtonSize.toPx()
            fun insideRow(position: Offset): Boolean =
                position.x in 0f..rowWidth && position.y in 0f..rowHeight
            awaitEachGesture {
                val down = awaitFirstDown(
                    requireUnconsumed = false,
                    pass = PointerEventPass.Initial,
                )
                // A touch that lands while the list is still flinging (or already
                // claimed by the scrollable for overscroll) only stops the scroll;
                // it must not start a press or a long-press timer.
                if (listState.isScrollInProgress || down.isConsumed) {
                    return@awaitEachGesture
                }
                val onEllipsis = showMenuButton && down.position.x >= rowWidth - menuButtonPx
                val session = controller.pressSession(item.id, rowBounds, down.id)
                if (!session.ownsPointer(down.id)) {
                    return@awaitEachGesture
                }
                val outcome = withTimeoutOrNull<RowPressOutcome>(ConversationRowLongPressMillis) {
                    var result: RowPressOutcome? = null
                    while (result == null) {
                        val event = awaitPointerEvent(PointerEventPass.Final)
                        val change = event.changes.firstOrNull { it.id == down.id }
                        result = when {
                            change == null -> RowPressOutcome.Cancelled
                            change.isConsumed || listState.isScrollInProgress ->
                                RowPressOutcome.ScrollCancelled
                            !change.pressed -> RowPressOutcome.Released(
                                position = change.position,
                                consumed = change.isConsumed,
                            )
                            !session.isLive -> RowPressOutcome.Cancelled
                            !insideRow(change.position) -> RowPressOutcome.Cancelled
                            else -> null
                        }
                    }
                    result ?: RowPressOutcome.Cancelled
                }
                when (outcome) {
                    null -> {
                        val stillOwner = session.ownsPointer(down.id)
                        var menuOpened = false
                        if (stillOwner) {
                            haptic.performHapticFeedback(HapticFeedbackType.LongPress)
                            menuOpened = controller.requestMenu(session, rowBounds)
                        }
                        if (stillOwner) {
                            // Keep the modal menu from scrolling the list underneath
                            // once this pointer has lifted into an interactive menu.
                            drainPointer(down.id)
                            if (!menuOpened && session.isLive) {
                                controller.releaseSession(session)
                            }
                        }
                    }
                    is RowPressOutcome.Released -> {
                        if (!session.ownsPointer(down.id)) return@awaitEachGesture
                        if (outcome.consumed) {
                            controller.releaseSession(session)
                        } else {
                            when {
                                !insideRow(outcome.position) -> controller.releaseSession(session)
                                controller.menuInteractiveState.value -> controller.releaseSession(session)
                                onEllipsis -> {
                                    if (!controller.requestMenu(session, rowBounds)) {
                                        controller.releaseSession(session)
                                    }
                                }
                                else -> {
                                    controller.cancelAllForPageTransition()
                                    callbacks.onOpenConversation(item.id)
                                }
                            }
                        }
                    }
                    RowPressOutcome.ScrollCancelled -> {
                        controller.cancelAllForScroll()
                    }
                    RowPressOutcome.Cancelled -> {
                        if (session.ownsPointer(down.id)) {
                            controller.releaseSession(session)
                        }
                    }
                }
            }
        }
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
                    val widthPx = coordinates.size.width
                    val heightPx = coordinates.size.height
                    val bounds = Rect(
                        left = position.x,
                        top = position.y,
                        right = position.x + widthPx,
                        bottom = position.y + heightPx,
                    )
                    if (rowBounds != bounds) rowBounds = bounds
                    if (!darkTheme && widthPx > 0 && heightPx > 0) {
                        controller.prewarmLiftShadow(widthPx, heightPx, localDensity.density)
                    }
                }
                .graphicsLayer {
                    val session = controller.activeSessionsState.value[item.id]
                    if (session != null && session.liveState.value) {
                        val scale = session.rowScale.value
                        scaleX = scale
                        scaleY = scale
                        translationX = session.rowShiftDp.value * density
                        transformOrigin = TransformOrigin.Center
                    }
                }
                .drawBehind {
                    val session = controller.activeSessionsState.value[item.id]
                    if (session != null && session.liveState.value) {
                        val corner = session.cornerProgress.value.coerceIn(0f, 1f)
                        val presence = session.surfacePresence.value.coerceIn(0f, 1f)
                        val halfHeight = size.height / 2f
                        val restRadius = ConversationRowRestRadius.toPx()
                        val radius = restRadius + (halfHeight - restRadius) * corner
                        val color = if (item.isCurrent) {
                            lerp(colors.fillSelected, colors.surfaceRaised, presence)
                        } else {
                            colors.surfaceRaised.copy(alpha = presence)
                        }
                        if (radius >= halfHeight - 0.5f) {
                            drawRoundRect(
                                color = color,
                                topLeft = Offset.Zero,
                                size = size,
                                cornerRadius = CornerRadius(halfHeight),
                            )
                        } else {
                            drawPath(
                                path = DrawerLiftShapePaths.path(size.width, size.height, radius),
                                color = color,
                            )
                        }
                    } else if (item.isCurrent) {
                        drawPath(
                            path = MobiShapes.Small.toPath(size.width, size.height, layoutDirection, this),
                            color = colors.fillSelected,
                        )
                    }
                }
                .then(if (selecting) Modifier.clipContentTo(MobiShapes.Small) else Modifier)
                .then(gestureModifier)
                .semantics(mergeDescendants = !selecting) {
                    selected = item.isCurrent
                    role = Role.Button
                    onClick {
                        if (selecting) {
                            callbacks.onToggleConversationSelection(item.id)
                        } else {
                            controller.cancelAllForPageTransition()
                            callbacks.onOpenConversation(item.id)
                        }
                        true
                    }
                    if (!selecting) {
                        onLongClick(label = actionsLabel) {
                            val bounds = rowBounds
                            val pointerId = PointerId(0)
                            val session = controller.pressSession(item.id, bounds, pointerId)
                            if (!controller.requestMenu(session, bounds)) {
                                controller.releaseSession(session)
                            }
                            true
                        }
                    }
                }
                .padding(
                    start = 12.dp,
                    end = when {
                        selecting -> 4.dp
                        showMenuButton -> 0.dp
                        else -> 12.dp
                    },
                ),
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
            if (showMenuButton) {
                DrawerConversationMenuButton(
                    contentDescription = actionsLabel,
                    tint = colors.textSecondary,
                    onOpenMenu = {
                        val session = controller.pressSession(item.id, rowBounds, PointerId(0))
                        if (!controller.requestMenu(session, rowBounds)) {
                            controller.releaseSession(session)
                        }
                    },
                )
            }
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
    }
}

@Composable
private fun DrawerConversationMenuButton(
    contentDescription: String,
    tint: Color,
    onOpenMenu: () -> Unit,
) {
    Box(
        modifier = Modifier
            .size(ConversationRowMenuButtonSize)
            .semantics(mergeDescendants = true) {
                this.contentDescription = contentDescription
                role = Role.Button
                onClick {
                    onOpenMenu()
                    true
                }
            },
        contentAlignment = Alignment.Center,
    ) {
        Icon(
            painter = painterResource(R.drawable.ic_conversation_more),
            contentDescription = null,
            tint = tint,
            modifier = Modifier.size(ConversationMenuIconSize),
        )
    }
}

@Composable
internal fun DrawerConversationMenuOverlay(
    controller: HomeDrawerMenuController,
    callbacks: HomeDrawerCallbacks,
) {
    val darkTheme = isSystemInDarkTheme()
    val overlayColors = if (darkTheme) MobiColors.Dark else MobiColors.Light
    CompositionLocalProvider(LocalMobiColors provides overlayColors) {
        val windowInfo = LocalWindowInfo.current
        val windowWidth = windowInfo.containerSize.width.toFloat()
        val windowHeight = windowInfo.containerSize.height.toFloat()
        Box(modifier = Modifier.fillMaxSize()) {
            Box(
                modifier = Modifier
                    .fillMaxSize()
                    .drawBehind {
                        val sessions = controller.activeSessionsState.value.values.toList()
                        if (sessions.isEmpty()) return@drawBehind
                        val scrim = controller.scrimProgress.value.coerceIn(0f, 1f)
                        if (scrim > 0.001f) {
                            val baseAlpha = if (darkTheme) {
                                ConversationMenuScrimAlphaDark
                            } else {
                                ConversationMenuScrimAlphaLight
                            }
                            val scrimPath = ComposePath().apply {
                                fillType = PathFillType.EvenOdd
                                addRect(Rect(0f, 0f, size.width, size.height))
                                for (session in sessions) {
                                    if (!session.liveState.value) continue
                                    val hole = sessionHoleRect(session)
                                    if (hole.width <= 0f || hole.height <= 0f) continue
                                    val corner = session.cornerProgress.value.coerceIn(0f, 1f)
                                    val scale = session.rowScale.value
                                    val halfHeight = hole.height / 2f
                                    val restRadius = ConversationRowRestRadius.toPx() * scale
                                    val radius = restRadius + (halfHeight - restRadius) * corner
                                    if (radius >= halfHeight - 0.5f) {
                                        addRoundRect(
                                            RoundRect(
                                                rect = hole,
                                                cornerRadius = CornerRadius(halfHeight),
                                            ),
                                        )
                                    } else {
                                        addPath(
                                            path = DrawerLiftShapePaths.path(hole.width, hole.height, radius),
                                            offset = Offset(hole.left, hole.top),
                                        )
                                    }
                                }
                            }
                            drawPath(
                                path = scrimPath,
                                color = Color.Black,
                                alpha = baseAlpha * scrim,
                            )
                        }
                        if (!darkTheme) {
                            for (session in sessions) {
                                if (!session.liveState.value) continue
                                val shadow = session.shadowProgress.value
                                if (shadow <= 0.002f) continue
                                val bounds = session.boundsState.value
                                if (bounds.width <= 0f || bounds.height <= 0f) continue
                                val scale = session.rowScale.value
                                val shiftPx = session.rowShiftDp.value * density
                                val centerX = (bounds.left + bounds.right) / 2f + shiftPx
                                val centerY = (bounds.top + bounds.bottom) / 2f
                                val boundsWidthPx = bounds.width.roundToInt().coerceAtLeast(1)
                                val boundsHeightPx = bounds.height.roundToInt().coerceAtLeast(1)
                                val shadowImage = DrawerConversationLiftShadow.image(
                                    widthPx = boundsWidthPx,
                                    heightPx = boundsHeightPx,
                                    density = density,
                                )
                                val paddingPx = DrawerConversationLiftShadow.paddingPx(density)
                                val dstWidth = ((bounds.width + paddingPx * 2f) * scale)
                                    .roundToInt()
                                    .coerceAtLeast(1)
                                val dstHeight = ((bounds.height + paddingPx * 2f) * scale)
                                    .roundToInt()
                                    .coerceAtLeast(1)
                                val dstX = (centerX - (bounds.width / 2f + paddingPx) * scale)
                                    .roundToInt()
                                val dstY = (centerY - (bounds.height / 2f + paddingPx) * scale)
                                    .roundToInt()
                                drawImage(
                                    image = shadowImage,
                                    dstOffset = IntOffset(dstX, dstY),
                                    dstSize = IntSize(dstWidth, dstHeight),
                                    alpha = (shadow / ConversationRowShadowStageTwo).coerceIn(0f, 1f),
                                    filterQuality = FilterQuality.Low,
                                )
                            }
                        }
                    },
            )
            DrawerMenuClickCatcher(controller)
            DrawerMenuFloatingCard(
                controller = controller,
                callbacks = callbacks,
                windowWidth = windowWidth,
                windowHeight = windowHeight,
            )
        }
    }
}

private fun DrawScope.sessionHoleRect(session: DrawerRowLiftSession): Rect {
    val bounds = session.boundsState.value
    val scale = session.rowScale.value
    val shiftPx = session.rowShiftDp.value * density
    val centerX = (bounds.left + bounds.right) / 2f + shiftPx
    val centerY = (bounds.top + bounds.bottom) / 2f
    val halfWidth = bounds.width * scale / 2f
    val halfHeight = bounds.height * scale / 2f
    return Rect(
        left = centerX - halfWidth - 0.5f,
        top = centerY - halfHeight - 0.5f,
        right = centerX + halfWidth + 0.5f,
        bottom = centerY + halfHeight + 0.5f,
    )
}

@Composable
private fun DrawerMenuClickCatcher(controller: HomeDrawerMenuController) {
    Box(
        modifier = Modifier
            .fillMaxSize()
            .graphicsLayer {
                val interactive = controller.menuInteractiveState.value
                translationX = if (interactive) 0f else -10_000f
                translationY = if (interactive) 0f else -10_000f
            }
            .pointerInput(controller) {
                detectTapGestures(onTap = { controller.dismissMenu() })
            },
    )
}

@Composable
private fun DrawerMenuFloatingCard(
    controller: HomeDrawerMenuController,
    callbacks: HomeDrawerCallbacks,
    windowWidth: Float,
    windowHeight: Float,
) {
    val localDensity = LocalDensity.current
    val menuWidthPx = with(localDensity) { ConversationMenuWidth.toPx() }
    val menuHeightPx = with(localDensity) {
        (ConversationMenuRowMinHeight * 4 + ConversationMenuVerticalPadding * 2).toPx()
    }
    val gapPx = with(localDensity) { ConversationMenuAnchorGap.toPx() }
    val edgePx = with(localDensity) { 8.dp.toPx() }
    val interactive = controller.menuInteractiveState.value
    Box(
        modifier = Modifier
            .graphicsLayer {
                val owner = controller.menuOwnerState.value
                if (owner == null || !owner.liveState.value) {
                    translationX = -10_000f
                    translationY = -10_000f
                    alpha = 0f
                    return@graphicsLayer
                }
                val bounds = owner.boundsState.value
                val scale = owner.rowScale.value
                val shiftPx = owner.rowShiftDp.value * this.density
                val centerX = (bounds.left + bounds.right) / 2f
                val centerY = (bounds.top + bounds.bottom) / 2f
                val halfWidth = bounds.width * scale / 2f
                val halfHeight = bounds.height * scale / 2f
                val rowLeft = centerX + shiftPx - halfWidth
                val rowTop = centerY - halfHeight
                val rowBottom = centerY + halfHeight
                val maxLeft = (windowWidth - menuWidthPx - edgePx).coerceAtLeast(edgePx)
                val left = rowLeft.coerceIn(edgePx, maxLeft)
                val showAbove = bounds.height > 0f &&
                    bounds.bottom + gapPx + menuHeightPx + edgePx > windowHeight
                val preferredTop = if (showAbove) {
                    rowTop - gapPx - menuHeightPx
                } else {
                    rowBottom + gapPx
                }
                val maxTop = (windowHeight - menuHeightPx - edgePx).coerceAtLeast(edgePx)
                val top = preferredTop.coerceIn(edgePx, maxTop)
                translationX = left
                translationY = top
                transformOrigin = TransformOrigin(0.5f, if (showAbove) 1f else 0f)
                val menuScaleValue = controller.menuScale.value
                scaleX = menuScaleValue
                scaleY = menuScaleValue
                alpha = controller.menuAlpha.value.coerceIn(0f, 1f)
            },
    ) {
        DrawerConversationMenuCard(
            interactive = interactive,
            onRename = {
                val owner = controller.menuOwnerState.value
                if (owner != null && controller.menuInteractiveState.value) {
                    val itemId = owner.itemId
                    controller.dismissMenu()
                    callbacks.onRenameConversation(itemId)
                }
            },
            onExport = {
                val owner = controller.menuOwnerState.value
                if (owner != null && controller.menuInteractiveState.value) {
                    val itemId = owner.itemId
                    controller.dismissMenu()
                    callbacks.onExportConversation(itemId)
                }
            },
            onMultiSelect = {
                val owner = controller.menuOwnerState.value
                if (owner != null && controller.menuInteractiveState.value) {
                    val itemId = owner.itemId
                    controller.dismissMenu()
                    callbacks.onMultiSelectConversation(itemId)
                }
            },
            onDelete = {
                val owner = controller.menuOwnerState.value
                if (owner != null && controller.menuInteractiveState.value) {
                    val itemId = owner.itemId
                    controller.dismissMenu()
                    callbacks.onDeleteConversation(itemId)
                }
            },
        )
    }
}
private object DrawerConversationLiftShadow {
    private data class CacheKey(
        val widthPx: Int,
        val heightPx: Int,
        val density: Float,
    )

    private val cache = LinkedHashMap<CacheKey, ImageBitmap>(4, 0.75f, true)
    private val pending = HashSet<CacheKey>()

    fun paddingPx(density: Float): Float = LiftShadowPaddingDp * density

    @Synchronized
    private fun cached(key: CacheKey): ImageBitmap? = cache[key]

    fun image(widthPx: Int, heightPx: Int, density: Float): ImageBitmap {
        val key = CacheKey(widthPx, heightPx, density)
        cached(key)?.let { return it }
        val image = render(widthPx, heightPx, density)
        synchronized(this) {
            cache[key]?.let { return it }
            cache[key] = image
            if (cache.size > 4) {
                cache.remove(cache.keys.first())
            }
        }
        return image
    }

    fun prewarm(
        widthPx: Int,
        heightPx: Int,
        density: Float,
        scope: CoroutineScope,
    ) {
        val key = CacheKey(widthPx, heightPx, density)
        synchronized(this) {
            if (cache.containsKey(key) || !pending.add(key)) return
        }
        scope.launch(Dispatchers.Default) {
            try {
                image(widthPx, heightPx, density)
            } finally {
                synchronized(this@DrawerConversationLiftShadow) {
                    pending.remove(key)
                }
            }
        }
    }

    private fun render(widthPx: Int, heightPx: Int, density: Float): ImageBitmap {
        val padPx = paddingPx(density).roundToInt().coerceAtLeast(1)
        val bitmap = Bitmap.createBitmap(
            widthPx + padPx * 2,
            heightPx + padPx * 2,
            Bitmap.Config.ARGB_8888,
        )
        val canvas = Canvas(bitmap)
        val left = padPx.toFloat()
        val top = padPx.toFloat()
        val right = left + widthPx
        val bottom = top + heightPx
        val radiusPx = heightPx / 2f
        drawLayer(
            canvas = canvas,
            left = left,
            top = top,
            right = right,
            bottom = bottom,
            radiusPx = radiusPx,
            alpha = LiftShadowNearAlpha,
            sigmaDp = LiftShadowNearSigmaDp,
            density = density,
            add = false,
        )
        drawLayer(
            canvas = canvas,
            left = left,
            top = top,
            right = right,
            bottom = bottom,
            radiusPx = radiusPx,
            alpha = LiftShadowFarAlpha,
            sigmaDp = LiftShadowFarSigmaDp,
            density = density,
            add = true,
        )
        // The cached shadow is painted above the real row, so cut out the row capsule.
        val clearPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.FILL
            color = android.graphics.Color.BLACK
            xfermode = PorterDuffXfermode(PorterDuff.Mode.CLEAR)
        }
        val clearPath = Path().apply {
            addRoundRect(RectF(left, top, right, bottom), radiusPx, radiusPx, Path.Direction.CW)
        }
        canvas.drawPath(clearPath, clearPaint)
        return bitmap.asImageBitmap()
    }

    private fun drawLayer(
        canvas: Canvas,
        left: Float,
        top: Float,
        right: Float,
        bottom: Float,
        radiusPx: Float,
        alpha: Float,
        sigmaDp: Float,
        density: Float,
        add: Boolean,
    ) {
        val sigmaPx = sigmaDp * density
        val blurRadiusPx = ((sigmaPx - 0.5f) / BlurMaskRadiusToSigmaFactor)
            .coerceAtLeast(0.1f)
        val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.FILL
            color = android.graphics.Color.argb((alpha * 255f).roundToInt(), 0, 0, 0)
            maskFilter = BlurMaskFilter(blurRadiusPx, BlurMaskFilter.Blur.NORMAL)
            if (add) {
                xfermode = PorterDuffXfermode(PorterDuff.Mode.ADD)
            }
        }
        val offsetY = LiftShadowOffsetYDp * density
        val path = Path().apply {
            addRoundRect(
                RectF(left, top + offsetY, right, bottom + offsetY),
                radiusPx,
                radiusPx,
                Path.Direction.CW,
            )
        }
        canvas.drawPath(path, paint)
    }
}

private class DrawerMenuHighlightMotion(
    private val scope: CoroutineScope,
) {
    private var topState by mutableFloatStateOf(0f)
    private var alphaState by mutableFloatStateOf(0f)
    private var alphaJob: Job? = null
    private var topJob: Job? = null

    val top: Float get() = topState
    val alpha: Float get() = alphaState

    fun startPress(rowTop: Float) {
        alphaJob?.cancel()
        topJob?.cancel()
        topState = rowTop
        alphaState = 0f
        animateAlphaTo(1f, ConversationMenuHighlightAppearSpring)
    }

    fun moveTo(rowTop: Float) {
        topJob?.cancel()
        val start = topState
        topJob = scope.launch {
            animate(
                initialValue = start,
                targetValue = rowTop,
                animationSpec = ConversationMenuHighlightSpring,
            ) { value, _ -> topState = value }
        }
    }

    fun fadeIn() {
        animateAlphaTo(1f, ConversationMenuHighlightAppearSpring)
    }

    fun fadeOut() {
        animateAlphaTo(0f, ConversationMenuHighlightFadeOutSpring)
    }

    fun clear() {
        alphaJob?.cancel()
        topJob?.cancel()
        topJob = null
        alphaJob = null
        alphaState = 0f
    }

    private fun animateAlphaTo(target: Float, animationSpec: SpringSpec<Float>) {
        alphaJob?.cancel()
        val start = alphaState
        alphaJob = scope.launch {
            animate(
                initialValue = start,
                targetValue = target,
                animationSpec = animationSpec,
            ) { value, _ -> alphaState = value }
        }
    }
}

@Composable
private fun DrawerConversationMenuCard(
    interactive: Boolean,
    onRename: () -> Unit,
    onExport: () -> Unit,
    onMultiSelect: () -> Unit,
    onDelete: () -> Unit,
) {
    val colors = LocalMobiColors.current
    val dark = isSystemInDarkTheme()
    val scope = rememberCoroutineScope()
    val highlight = remember(scope) { DrawerMenuHighlightMotion(scope) }
    val currentOnRename by rememberUpdatedState(onRename)
    val currentOnExport by rememberUpdatedState(onExport)
    val currentOnMultiSelect by rememberUpdatedState(onMultiSelect)
    val currentOnDelete by rememberUpdatedState(onDelete)
    LaunchedEffect(interactive) {
        if (!interactive) {
            highlight.clear()
        }
    }
    val cardPointerModifier = if (interactive) {
        Modifier.pointerInput(interactive) {
            val cardWidth = size.width.toFloat()
            val cardHeight = size.height.toFloat()
            val topPaddingPx = ConversationMenuVerticalPadding.toPx()
            val rowHeightPx = ConversationMenuRowMinHeight.toPx()
            val contentInsetPx = ConversationMenuPressInset.toPx()
            val contentCornerRadiusPx = ConversationMenuHighlightCorner.toPx()
            fun contentRowAt(position: Offset): Int? {
                val left = contentInsetPx
                val right = cardWidth - contentInsetPx
                val top = topPaddingPx
                val bottom = cardHeight - topPaddingPx
                if (position.x < left || position.x > right) return null
                if (position.y < top || position.y >= bottom) return null
                // The content area is the card inset 8dp with 20dp concentric corners.
                val cornerCenterX = when {
                    position.x < left + contentCornerRadiusPx -> left + contentCornerRadiusPx
                    position.x > right - contentCornerRadiusPx -> right - contentCornerRadiusPx
                    else -> null
                }
                val cornerCenterY = when {
                    position.y < top + contentCornerRadiusPx -> top + contentCornerRadiusPx
                    position.y > bottom - contentCornerRadiusPx -> bottom - contentCornerRadiusPx
                    else -> null
                }
                if (cornerCenterX != null && cornerCenterY != null) {
                    val dx = position.x - cornerCenterX
                    val dy = position.y - cornerCenterY
                    if (dx * dx + dy * dy > contentCornerRadiusPx * contentCornerRadiusPx) {
                        return null
                    }
                }
                return ((position.y - top) / rowHeightPx)
                    .toInt()
                    .coerceIn(0, 3)
            }
            fun rowTop(index: Int): Float = topPaddingPx + index * rowHeightPx
            awaitEachGesture {
                val down = awaitFirstDown(requireUnconsumed = false)
                down.consume()
                val startIndex = contentRowAt(down.position)
                if (startIndex == null) {
                    drainPointer(down.id)
                    return@awaitEachGesture
                }
                var targetIndex: Int? = startIndex
                highlight.startPress(rowTop(startIndex))
                var released = false
                var releaseIndex: Int? = null
                try {
                    while (true) {
                        val event = awaitPointerEvent()
                        val change = event.changes.firstOrNull { it.id == down.id } ?: break
                        change.consume()
                        if (!change.pressed) {
                            released = true
                            releaseIndex = contentRowAt(change.position)
                            break
                        }
                        val index = contentRowAt(change.position)
                        if (index == null) {
                            if (targetIndex != null) {
                                targetIndex = null
                                highlight.fadeOut()
                            }
                        } else if (index != targetIndex) {
                            val reentering = targetIndex == null
                            targetIndex = index
                            if (reentering) {
                                highlight.fadeIn()
                            }
                            highlight.moveTo(rowTop(index))
                        }
                    }
                } finally {
                    targetIndex = null
                    if (!released) {
                        highlight.fadeOut()
                    }
                }
                if (released) {
                    highlight.clear()
                    when (releaseIndex) {
                        0 -> currentOnRename()
                        1 -> currentOnExport()
                        2 -> currentOnMultiSelect()
                        3 -> currentOnDelete()
                    }
                }
            }
        }
    } else {
        Modifier
    }
    Box(
        modifier = Modifier
            .width(ConversationMenuWidth)
            .then(
                if (interactive) {
                    Modifier
                } else {
                    Modifier.clearAndSetSemantics { }
                }
            )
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
                    topLeft = Offset(-padPx.toFloat(), -padPx.toFloat()),
                )
            }
            .background(colors.surfaceRaised, MobiShapes.Large)
            .clipContentTo(MobiShapes.Large)
            .then(cardPointerModifier),
    ) {
        Box(
            modifier = Modifier
                .matchParentSize()
                .drawBehind {
                    if (!interactive) return@drawBehind
                    val alpha = highlight.alpha.coerceIn(0f, 1f)
                    if (alpha <= 0.001f) return@drawBehind
                    val inset = ConversationMenuPressInset.toPx()
                    val top = highlight.top
                    val highlightWidth = size.width - inset * 2f
                    val highlightHeight = ConversationMenuRowMinHeight.toPx()
                    val path = DrawerLiftShapePaths.path(
                        width = highlightWidth,
                        height = highlightHeight,
                        radiusPx = ConversationMenuHighlightCorner.toPx(),
                    )
                    translate(left = inset, top = top) {
                        drawPath(
                            path = path,
                            color = if (dark) ConversationMenuHighlightDark else colors.fillSelected,
                            alpha = alpha,
                        )
                    }
                },
        )
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(vertical = ConversationMenuVerticalPadding),
        ) {
            DrawerConversationMenuItem(
                iconRes = R.drawable.ic_conversation_rename,
                text = stringResource(R.string.rename_conversation),
                iconTint = colors.textSecondary,
                textColor = colors.textPrimary,
                interactive = interactive,
                onClick = onRename,
            )
            DrawerConversationMenuItem(
                iconRes = R.drawable.ic_conversation_export,
                text = stringResource(R.string.drawer_export_conversation),
                iconTint = colors.textSecondary,
                textColor = colors.textPrimary,
                interactive = interactive,
                onClick = onExport,
            )
            DrawerConversationMenuItem(
                iconRes = R.drawable.ic_conversation_multi_select,
                text = stringResource(R.string.drawer_multi_select),
                iconTint = colors.textSecondary,
                textColor = colors.textPrimary,
                interactive = interactive,
                onClick = onMultiSelect,
            )
            DrawerConversationMenuItem(
                iconRes = R.drawable.ic_conversation_delete,
                text = stringResource(R.string.delete),
                iconTint = colors.textDestructive,
                textColor = colors.textDestructive,
                interactive = interactive,
                onClick = onDelete,
            )
        }
    }
}

@Composable
private fun DrawerConversationMenuItem(
    iconRes: Int,
    text: String,
    iconTint: Color,
    textColor: Color,
    interactive: Boolean,
    onClick: () -> Unit,
) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .heightIn(min = ConversationMenuRowMinHeight)
            .semantics(mergeDescendants = true) {
                role = Role.Button
                if (interactive) {
                    onClick {
                        onClick()
                        true
                    }
                }
            }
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

private object DrawerConversationMenuShadow {
    private data class CacheKey(
        val widthPx: Int,
        val heightPx: Int,
        val density: Float,
        val radiusDp: Float,
        val paddingDp: Float,
    )

    private val cache = LinkedHashMap<CacheKey, ImageBitmap>(8, 0.75f, true)

    fun image(
        widthPx: Int,
        heightPx: Int,
        density: Float,
        radiusDp: Float,
        paddingDp: Float,
    ): ImageBitmap {
        val newKey = CacheKey(widthPx, heightPx, density, radiusDp, paddingDp)
        cache[newKey]?.let { return it }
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
        val image = bitmap.asImageBitmap()
        cache[newKey] = image
        if (cache.size > 4) {
            cache.remove(cache.keys.first())
        }
        return image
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
    if (state.selection.isSelecting) {
        DrawerSelectionActionBar(selection = state.selection, callbacks = callbacks)
        return
    }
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
private fun DrawerSelectionActionBar(
    selection: HomeDrawerSelectionState,
    callbacks: HomeDrawerCallbacks,
) {
    val colors = LocalMobiColors.current
    val stackButtons = LocalDensity.current.fontScale > 1.1f
    val deleteText = stringResource(R.string.delete_conversations_count, selection.checkedCount)
    val exportText = stringResource(
        if (selection.isExporting) {
            R.string.exporting_conversations
        } else {
            R.string.export_conversations
        }
    )
    val barModifier = Modifier
        .fillMaxWidth()
        .padding(horizontal = 14.dp, vertical = 10.dp)
    if (stackButtons) {
        Column(
            modifier = barModifier,
            verticalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            DrawerSelectionActionButton(
                text = deleteText,
                enabled = selection.bulkDeleteEnabled,
                textColor = colors.textDestructive,
                onClick = callbacks::onBulkDelete,
                modifier = Modifier.fillMaxWidth().homeResourceId("btn_drawer_delete"),
            )
            DrawerSelectionActionButton(
                text = exportText,
                enabled = selection.bulkExportEnabled,
                textColor = colors.textPrimary,
                onClick = callbacks::onBulkExport,
                modifier = Modifier.fillMaxWidth().homeResourceId("btn_drawer_export"),
            )
        }
    } else {
        Row(
            modifier = barModifier,
            horizontalArrangement = Arrangement.spacedBy(8.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            DrawerSelectionActionButton(
                text = deleteText,
                enabled = selection.bulkDeleteEnabled,
                textColor = colors.textDestructive,
                onClick = callbacks::onBulkDelete,
                modifier = Modifier.weight(1f).homeResourceId("btn_drawer_delete"),
            )
            DrawerSelectionActionButton(
                text = exportText,
                enabled = selection.bulkExportEnabled,
                textColor = colors.textPrimary,
                onClick = callbacks::onBulkExport,
                modifier = Modifier.weight(1f).homeResourceId("btn_drawer_export"),
            )
        }
    }
}

@Composable
private fun DrawerSelectionActionButton(
    text: String,
    enabled: Boolean,
    textColor: Color,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val colors = LocalMobiColors.current
    val interaction = remember { MutableInteractionSource() }
    Box(
        modifier = modifier
            .heightIn(min = 44.dp)
            .background(colors.surfaceRaised, MobiShapes.Content)
            .clipContentTo(MobiShapes.Content)
            .clickable(
                interactionSource = interaction,
                indication = ripple(color = colors.textPrimary.copy(alpha = 0.10f)),
                enabled = enabled,
                role = Role.Button,
                onClick = onClick,
            )
            .padding(horizontal = 12.dp),
        contentAlignment = Alignment.Center,
    ) {
        Text(
            text = text,
            color = if (enabled) textColor else colors.textTertiary,
            style = MobiTypography.Title,
            fontFamily = FontFamily.SansSerif,
            textAlign = TextAlign.Center,
            maxLines = 2,
            overflow = TextOverflow.Ellipsis,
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
