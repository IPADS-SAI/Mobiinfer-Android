package com.mobiinfer.demo.ui.home

import android.view.View
import android.widget.ImageView
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.combinedClickable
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
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.layout.ContentScale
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
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import com.mobiinfer.demo.R

/** Width of the conversation drawer content, matching the former XML drawer. */
val HomeDrawerWidth: Dp = 304.dp

/** One conversation row in the drawer. Title and time are already display-ready. */
@Immutable
data class HomeDrawerConversationItem(
    val id: String,
    val title: String,
    val timeLabel: String,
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
    fun onOpenRolePresets()
    fun onCompactContext()
    fun onExportConversation()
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
 * `settings_card_surface` background and fills the remaining height with the
 * conversation list.
 *
 * [HomeDrawerUiState] is projected from the existing controller: conversation
 * items carry the display title (`ConversationStore.displayTitle`) and the
 * `MM-dd HH:mm` timestamp, selection fields mirror the adapter counters and
 * enabled flags, and the version label is already formatted with
 * `version_label`. All callbacks delegate to the existing host actions; the
 * host closes the drawer in the same places the former click listeners did.
 */
@Composable
fun HomeDrawer(
    state: HomeDrawerUiState,
    callbacks: HomeDrawerCallbacks,
    modifier: Modifier = Modifier,
    contentPadding: PaddingValues = PaddingValues(),
) {
    Column(
        modifier = modifier
            .fillMaxHeight()
            .width(HomeDrawerWidth)
            .background(colorResource(R.color.settings_card_surface))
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
                .background(colorResource(R.color.settings_divider)),
        )
        DrawerFooter(state = state, callbacks = callbacks)
    }
}

@Composable
private fun DrawerBrandHeader() {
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
                color = colorResource(R.color.settings_text_primary),
                fontSize = 16.sp,
                fontWeight = FontWeight.Bold,
                fontFamily = FontFamily.SansSerif,
            )
            Text(
                text = stringResource(R.string.drawer_brand_tagline),
                modifier = Modifier.padding(top = 1.dp),
                color = colorResource(R.color.settings_text_secondary),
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
                color = colorResource(R.color.settings_section_header),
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
    val shape = RoundedCornerShape(12.dp)
    val interaction = remember { MutableInteractionSource() }
    val rippleColor = drawerRowRippleColor()
    val clickModifier = if (selecting) {
        Modifier.clickable(
            interactionSource = interaction,
            indication = ripple(color = rippleColor),
            role = Role.Button,
            onClick = { callbacks.onToggleConversationSelection(item.id) },
        )
    } else {
        val renameLabel = stringResource(R.string.rename_conversation)
        Modifier.combinedClickable(
            interactionSource = interaction,
            indication = ripple(color = rippleColor),
            role = Role.Button,
            onLongClickLabel = renameLabel,
            onLongClick = { callbacks.onRenameConversation(item.id) },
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
                .clip(shape)
                .background(
                    if (item.isCurrent) {
                        colorResource(R.color.primary_container)
                    } else {
                        Color.Transparent
                    }
                )
                .then(clickModifier)
                .semantics { selected = item.isCurrent }
                .padding(start = 12.dp, end = 6.dp, top = 10.dp, bottom = 10.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Column(modifier = Modifier.weight(1f)) {
                Text(
                    text = item.title,
                    modifier = Modifier.fillMaxWidth(),
                    color = if (item.isCurrent) {
                        colorResource(R.color.settings_uncensored_on_text)
                    } else {
                        colorResource(R.color.settings_text_primary)
                    },
                    fontSize = 14.sp,
                    fontWeight = if (item.isCurrent) FontWeight.Bold else FontWeight.Normal,
                    fontFamily = FontFamily.SansSerif,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
                Text(
                    text = item.timeLabel,
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(top = 2.dp),
                    color = colorResource(R.color.settings_conv_time),
                    fontSize = 11.5.sp,
                    fontFamily = FontFamily.SansSerif,
                    maxLines = 1,
                    style = TextStyle(fontFeatureSettings = "tnum"),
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
                        checkedColor = colorResource(R.color.primary),
                        uncheckedColor = colorResource(R.color.on_surface_variant),
                        checkmarkColor = colorResource(R.color.on_primary),
                    ),
                )
            } else {
                DrawerDeleteButton(onClick = { callbacks.onDeleteConversation(item.id) })
            }
        }
    }
}

@Composable
private fun DrawerDeleteButton(onClick: () -> Unit) {
    val interaction = remember { MutableInteractionSource() }
    val rippleColor = drawerRowRippleColor()
    Box(
        modifier = Modifier
            .homeResourceId("btn_conv_delete")
            .size(32.dp)
            .alpha(0.50f)
            .clickable(
                interactionSource = interaction,
                indication = ripple(color = rippleColor, bounded = false),
                role = Role.Button,
                onClick = onClick,
            ),
        contentAlignment = Alignment.Center,
    ) {
        Icon(
            painter = painterResource(R.drawable.ic_delete),
            contentDescription = stringResource(R.string.delete),
            tint = colorResource(R.color.settings_text_secondary),
            modifier = Modifier.size(18.dp),
        )
    }
}

@Composable
private fun DrawerFooter(
    state: HomeDrawerUiState,
    callbacks: HomeDrawerCallbacks,
) {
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
                colorResource(R.color.settings_text_secondary)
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
            iconRes = R.drawable.ic_share,
            title = stringResource(R.string.export_chat_markdown),
            onClick = callbacks::onExportConversation,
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
    val interaction = remember { MutableInteractionSource() }
    val rippleColor = drawerRowRippleColor()
    val resolvedIconTint = iconTint ?: colorResource(R.color.settings_text_secondary)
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
            color = colorResource(R.color.settings_text_primary),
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
    val active = activeRoleName != null
    val shape = RoundedCornerShape(if (active) 10.dp else 12.dp)
    val background = colorResource(
        if (active) R.color.settings_ready_badge_bg else R.color.surface_container
    )
    val textColor = colorResource(
        if (active) R.color.settings_ready_badge_text else R.color.settings_text_secondary
    )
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
    Box(
        modifier = Modifier
            .clip(RoundedCornerShape(12.dp))
            .background(colorResource(R.color.surface_container))
            .padding(horizontal = 8.dp, vertical = 3.dp),
    ) {
        Text(
            text = label,
            color = colorResource(R.color.settings_text_secondary),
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
