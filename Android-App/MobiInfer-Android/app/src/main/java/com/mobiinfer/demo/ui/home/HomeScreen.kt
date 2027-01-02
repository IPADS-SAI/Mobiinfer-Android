package com.mobiinfer.demo.ui.home

import android.content.Context
import android.content.ContextWrapper
import androidx.activity.ComponentActivity
import androidx.activity.OnBackPressedCallback
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.WindowInsetsSides
import androidx.compose.foundation.layout.displayCutout
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.ime
import androidx.compose.foundation.layout.only
import androidx.compose.foundation.layout.systemBars
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.layout.windowInsetsPadding
import androidx.compose.foundation.lazy.LazyListState
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.material3.DrawerValue
import androidx.compose.material3.ModalNavigationDrawer
import androidx.compose.material3.rememberDrawerState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.Immutable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.snapshotFlow
import androidx.compose.ui.Alignment
import androidx.compose.ui.ExperimentalComposeUiApi
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.colorResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.semantics.testTagsAsResourceId
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import com.mobiinfer.demo.R
import com.mobiinfer.demo.ui.components.MobiConfirmDialog
import com.mobiinfer.demo.ui.theme.LocalMobiColors
import com.mobiinfer.demo.ui.theme.MobiColors
import com.mobiinfer.demo.ui.theme.MobiTheme
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.launch

/**
 * Maximum width of the centered homepage content column. Matches the legacy
 * AdaptiveColumnLayout maxWidthDp = 640 set in MainActivity.
 */
val HomeContentMaxWidth: Dp = 640.dp

/**
 * Translucent black scrim used while the conversation drawer is open. Slightly
 * lighter than the legacy 60% scrim so the system status bar icons stay
 * readable over the scrim while the dimmed surface remains continuous behind
 * the status bar.
 */
private val HomeDrawerScrimColor = Color(0x6B000000)

/**
 * State of the legacy loading_overlay (tv_loading_text + visibility).
 *
 * The host keeps the existing suppression rules from observeEngineState():
 * inline model loads and quiet reloads do not show the full-screen overlay.
 *
 * @param message already-resolved text for tv_loading_text; null falls back to
 *   the existing R.string.status_loading default used by HomeLoadingOverlay.
 */
@Immutable
internal data class HomeScreenLoadingState(
    val visible: Boolean = false,
    val message: String? = null,
)

/** Resolved content for the shared destructive confirmation dialog hosted by HomeScreen. */
@Immutable
internal data class HomeConfirmDialogState(
    val title: String,
    val message: String,
    val confirmText: String,
    val dismissText: String,
    val warningText: String? = null,
    val countdownSeconds: Int = 0,
)

internal class HomeScreenCallbacks(
    val topChrome: HomeTopChromeCallbacks,
    val drawer: HomeDrawerCallbacks,
    val input: HomeInputBarCallbacks = HomeInputBarCallbacks(),
    val onDrawerDismissRequest: () -> Unit = {},
    val onConfirmDialogConfirm: () -> Unit = {},
    val onConfirmDialogDismiss: () -> Unit = {},
)

/**
 * Centered homepage content, with drawer visibility owned by the host.
 *
 * The host keeps the Compose root full-bleed; this screen owns display-cutout,
 * system-bar and IME insets for the chat column and loading overlay while the
 * drawer sheet extends behind system bars with its content safe-padded.
 */
@OptIn(ExperimentalComposeUiApi::class)
@Composable
internal fun HomeScreen(
    homeUi: HomeUiStateHolder,
    callbacks: HomeScreenCallbacks,
    chatListState: HomeChatListState,
    markdownRenderers: HomeMarkdownRenderers,
    modifier: Modifier = Modifier,
    chatListCallbacks: HomeChatListCallbacks = HomeChatListCallbacks(),
    listState: LazyListState = rememberLazyListState(),
    scrollController: HomeChatScrollController? = null,
    isHostAlive: () -> Boolean = { true },
    chatListContentPadding: PaddingValues = PaddingValues(),
    drawerContentPadding: PaddingValues = PaddingValues(),
    renderDrawerOverlay: Boolean = true,
) {
    HomeTheme {
        val resolvedScrollController = rememberAttachedHomeScrollController(
            provided = scrollController,
            listState = listState,
            // Same index space as HomeChatList's LazyColumn items, without
            // allocating a mapped snapshot on every scroll-controller query.
            itemCountProvider = { chatListState.orderedIds.size },
            isHostAlive = isHostAlive,
        )
        val drawerVisible = homeUi.drawerVisible
        val latestDrawerVisible = rememberUpdatedState(drawerVisible)
        val drawerState = rememberDrawerState(
            initialValue = if (drawerVisible) DrawerValue.Open else DrawerValue.Closed,
            confirmStateChange = { target -> target == DrawerValue.Closed || latestDrawerVisible.value },
        )
        val scope = rememberCoroutineScope()
        val menuController = remember(scope) { HomeDrawerMenuController(scope) }
        val drawerSelectionIsSelecting = homeUi.drawerState().selection.isSelecting
        LaunchedEffect(drawerSelectionIsSelecting) {
            if (drawerSelectionIsSelecting) {
                menuController.cancelAllForPageTransition()
            }
        }
        LaunchedEffect(drawerVisible, renderDrawerOverlay) {
            if (!renderDrawerOverlay) return@LaunchedEffect
            if (drawerVisible) {
                drawerState.open()
            } else {
                menuController.cancelAllForPageTransition()
                drawerState.close()
                // Material 3's ModalNavigationDrawer calls updateAnchors(newAnchors)
                // with newTarget = null when drawer pixel width grows across resizes
                // (e.g. split-screen / foldable fold), snapping a Closed drawer to
                // Open if the previous negative offset is closer to 0f than to the
                // wider negative anchor. Keep a closed drawer snapped shut whenever
                // host state says drawerVisible == false.
                snapshotFlow {
                    drawerState.currentValue != DrawerValue.Closed ||
                        drawerState.targetValue != DrawerValue.Closed
                }.collect { driftedOpen ->
                    if (driftedOpen) {
                        drawerState.snapTo(DrawerValue.Closed)
                    }
                }
            }
        }
        val dismissDrawer = rememberUpdatedState(callbacks.onDrawerDismissRequest)
        LaunchedEffect(drawerVisible, renderDrawerOverlay) {
            if (!drawerVisible || !renderDrawerOverlay) return@LaunchedEffect
            snapshotFlow { drawerState.currentValue }.first { it == DrawerValue.Open }
            snapshotFlow { drawerState.currentValue }.first { it == DrawerValue.Closed }
            dismissDrawer.value()
        }

        val content: @Composable () -> Unit = {
            Box(
                modifier = modifier
                    .fillMaxSize()
                    .background(colorResource(R.color.chat_canvas)),
            ) {
                Box(
                    modifier = Modifier
                        .align(Alignment.TopCenter)
                        .fillMaxHeight()
                        .fillMaxWidth()
                        .windowInsetsPadding(WindowInsets.displayCutout)
                        .windowInsetsPadding(WindowInsets.systemBars)
                        .windowInsetsPadding(WindowInsets.ime),
                ) {
                    Column(
                        modifier = Modifier
                            .align(Alignment.TopCenter)
                            .fillMaxHeight()
                            .widthIn(max = HomeContentMaxWidth)
                            .fillMaxWidth(),
                    ) {
                        HomeTopChrome(
                            readState = homeUi::topChromeState,
                            callbacks = callbacks.topChrome,
                            modifier = Modifier.fillMaxWidth(),
                        )
                        HomeChatList(
                            state = chatListState,
                            markdownRenderers = markdownRenderers,
                            onContentLayoutChanged = resolvedScrollController::onContentLayoutChanged,
                            callbacks = chatListCallbacks,
                            modifier = Modifier
                                .weight(1f)
                                .fillMaxWidth()
                                .homeChatScrollTouch(resolvedScrollController),
                            listState = listState,
                            contentPadding = chatListContentPadding,
                        )
                        HomeInputBar(
                            readState = { homeUi.inputBar },
                            callbacks = callbacks.input,
                            modifier = Modifier.fillMaxWidth(),
                            controller = homeUi.inputController,
                            holdToTalkLevel = homeUi.holdToTalkLevel,
                        )
                    }
                }

                Box(
                    modifier = Modifier
                        .fillMaxSize()
                        .windowInsetsPadding(WindowInsets.displayCutout)
                        .windowInsetsPadding(WindowInsets.systemBars)
                        .windowInsetsPadding(WindowInsets.ime),
                ) {
                    HomeScreenLoadingOverlay(homeUi)
                }
            }
        }

        Box(modifier = Modifier.fillMaxSize().semantics { testTagsAsResourceId = true }) {
            if (renderDrawerOverlay) {
                val isDrawerOpen = drawerVisible && drawerState.isOpen
                ModalNavigationDrawer(
                    drawerState = drawerState,
                    gesturesEnabled = isDrawerOpen,
                    scrimColor = HomeDrawerScrimColor,
                    drawerContent = {
                        val drawerColors = if (isSystemInDarkTheme()) MobiColors.Dark else MobiColors.Light
                        CompositionLocalProvider(LocalMobiColors provides drawerColors) {
                            Box(
                                modifier = Modifier
                                    .fillMaxHeight()
                                    .width(HomeDrawerWidth)
                                    .background(drawerColors.backgroundGrouped),
                            ) {
                                HomeDrawer(
                                    state = homeUi.drawerState(),
                                    callbacks = callbacks.drawer,
                                    modifier = Modifier
                                        .fillMaxHeight()
                                        .windowInsetsPadding(
                                            WindowInsets.displayCutout.only(
                                                WindowInsetsSides.Top + WindowInsetsSides.Bottom + WindowInsetsSides.Start
                                            )
                                        )
                                        .windowInsetsPadding(
                                            WindowInsets.systemBars.only(
                                                WindowInsetsSides.Top + WindowInsetsSides.Bottom + WindowInsetsSides.Start
                                            )
                                        )
                                        .windowInsetsPadding(WindowInsets.ime),
                                    contentPadding = drawerContentPadding,
                                    menuController = menuController,
                                )
                            }
                        }
                    },
                    content = content,
                )
                HomeDrawerMenuOverlayHost(
                    controller = menuController,
                    drawerCallbacks = callbacks.drawer,
                )
            } else {
                content()
            }
        }

        homeUi.confirmDialog?.let { dialog ->
            MobiTheme(dark = isSystemInDarkTheme()) {
                MobiConfirmDialog(
                    title = dialog.title,
                    message = dialog.message,
                    confirmText = dialog.confirmText,
                    dismissText = dialog.dismissText,
                    onConfirm = callbacks.onConfirmDialogConfirm,
                    onDismiss = callbacks.onConfirmDialogDismiss,
                    warningText = dialog.warningText,
                    countdownSeconds = dialog.countdownSeconds,
                )
            }
        }
    }
}

@Composable
private fun HomeScreenLoadingOverlay(homeUi: HomeUiStateHolder) {
    val loading = homeUi.loading
    HomeLoadingOverlay(
        visible = loading.visible,
        modifier = Modifier.fillMaxSize(),
        message = loading.message ?: stringResource(R.string.status_loading),
    )
}

@Composable
internal fun Modifier.homeResourceId(id: String): Modifier =
    testTag("${LocalContext.current.packageName}:id/$id")

/**
 * Attaches a host-provided [HomeChatScrollController] to the composed list
 * state, or creates and attaches one when the host did not pass a controller.
 *
 * For a provided controller this mirrors rememberHomeChatScrollController():
 * LocalView.current is the one-shot pre-draw host, the composition's coroutine
 * scope owns the observers, and detach() runs when HomeScreen leaves the
 * composition. Do not attach the same controller elsewhere while HomeScreen is
 * active. In the host-provided path the controller keeps the isHostAlive check
 * it was constructed with; [isHostAlive] only applies to the internally created
 * controller.
 */
@Composable
private fun rememberAttachedHomeScrollController(
    provided: HomeChatScrollController?,
    listState: LazyListState,
    itemCountProvider: () -> Int,
    isHostAlive: () -> Boolean,
): HomeChatScrollController {
    if (provided == null) {
        return rememberHomeChatScrollController(
            listState = listState,
            itemCountProvider = itemCountProvider,
            isHostAlive = isHostAlive,
        )
    }
    val hostView = LocalView.current
    val scope = rememberCoroutineScope()
    val latestItemCountProvider = rememberUpdatedState(itemCountProvider)
    DisposableEffect(provided, listState, hostView) {
        provided.attach(
            listState = listState,
            scope = scope,
            preDrawHost = hostView,
            itemCountProvider = { latestItemCountProvider.value() },
        )
        onDispose {
            provided.detach()
        }
    }
    return provided
}


@Composable
private fun HomeDrawerMenuOverlayHost(
    controller: HomeDrawerMenuController,
    drawerCallbacks: HomeDrawerCallbacks,
) {
    DrawerConversationMenuOverlay(
        controller = controller,
        callbacks = drawerCallbacks,
    )
    HomeDrawerMenuBackHandlerHost(controller)
}

@Composable
private fun HomeDrawerMenuBackHandlerHost(controller: HomeDrawerMenuController) {
    val context = LocalContext.current
    val activity = remember(context) { context.findComponentActivity() }
    val scope = rememberCoroutineScope()
    DisposableEffect(activity, controller) {
        if (activity == null) {
            onDispose {}
        } else {
            val callback = object : OnBackPressedCallback(false) {
                override fun handleOnBackPressed() {
                    controller.dismissMenu()
                }
            }
            activity.onBackPressedDispatcher.addCallback(activity, callback)
            val job = scope.launch {
                snapshotFlow { controller.menuInteractiveState.value }
                    .collect { callback.isEnabled = it }
            }
            onDispose {
                job.cancel()
                callback.remove()
            }
        }
    }
}

private tailrec fun Context.findComponentActivity(): ComponentActivity? = when (this) {
    is ComponentActivity -> this
    is ContextWrapper -> baseContext.findComponentActivity()
    else -> null
}
