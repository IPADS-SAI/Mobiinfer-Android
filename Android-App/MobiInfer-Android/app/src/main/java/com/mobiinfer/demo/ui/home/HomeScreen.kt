package com.mobiinfer.demo.ui.home

import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.lazy.LazyListState
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.material3.DrawerValue
import androidx.compose.material3.ModalDrawerSheet
import androidx.compose.material3.ModalNavigationDrawer
import androidx.compose.material3.rememberDrawerState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.Immutable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.State
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.RectangleShape
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.res.colorResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import com.mobiinfer.demo.R
import io.noties.markwon.Markwon

/**
 * Maximum width of the centered homepage content column. Matches the legacy
 * AdaptiveColumnLayout maxWidthDp = 640 set in MainActivity.
 */
val HomeContentMaxWidth: Dp = 640.dp

/**
 * Legacy DrawerLayout.DEFAULT_SCRIM_COLOR (60% black) used while the
 * conversation drawer is open.
 */
private val HomeDrawerScrimColor = Color(0x99000000)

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

/**
 * Immutable snapshot consumed by [HomeScreen]. Every field is projected by
 * MainActivity / the existing coordinators from their current state machines;
 * HomeScreen only renders these values and never owns business state.
 *
 * @param drawerVisible intended drawer visibility, the single source of truth
 *   for the drawer. The host sets it to true from the menu callback and to
 *   false through closeDrawer() for the scrim tap, back key and every drawer
 *   action, running the legacy onDrawerClosed side effects (for example
 *   clearing batch selection) on the transition to false. [HomeScreen] only
 *   animates the Material drawer state toward this value and never reports
 *   animation state back to the host. Ignored when the host owns the drawer
 *   container (renderDrawerOverlay=false).
 */
internal data class HomeScreenState(
    val topChrome: HomeTopChromeState,
    val inputBar: HomeInputBarUiState = HomeInputBarUiState(),
    val drawer: HomeDrawerUiState = HomeDrawerUiState(),
    val loading: HomeScreenLoadingState = HomeScreenLoadingState(),
    val drawerVisible: Boolean = false,
)

/**
 * Top-level callbacks forwarded to the child components.
 *
 * [topChrome], [input] and [drawer] are the existing component callback bundles;
 * every business rule stays in the host. [onDrawerDismissRequest] is invoked
 * when the drawer scrim is tapped, asking the host to close the drawer and run
 * the legacy close side effects. No loading callback exists because
 * HomeLoadingOverlay only consumes touches.
 */
internal class HomeScreenCallbacks(
    val topChrome: HomeTopChromeCallbacks,
    val drawer: HomeDrawerCallbacks,
    val input: HomeInputBarCallbacks = HomeInputBarCallbacks(),
    val onDrawerDismissRequest: () -> Unit = {},
)

/**
 * Homepage host skeleton for the Compose homepage layout.
 *
 * Composition hierarchy (legacy DrawerLayout -> chat_root equivalent):
 * 1. Full-screen root Box = chat_root: paints the legacy colorBackground over
 *    the full width and hosts both the centered content column and the loading
 *    overlay.
 * 2. Centered content Column (max [HomeContentMaxWidth] = 640dp, matching
 *    AdaptiveColumnLayout): fixed [HomeTopChrome] at the top, [HomeChatList]
 *    with weight(1f), and [HomeInputBar] at the bottom. The top chrome remains
 *    fixed; per HomeChrome, the legacy AppBar's CollapsingToolbarLayout wraps
 *    only the pinned toolbar and has no visible collapse translation.
 * 3. [HomeLoadingOverlay] fills the whole root (chat_root full width, including
 *    the gutters beside the 640dp column) and is composed before the drawer, so
 *    it covers the top chrome, chat list and input bar without covering the
 *    drawer.
 * 4. Drawer overlay: ModalNavigationDrawer with scrim and [HomeDrawer] at its
 *    fixed 304dp width; a transparent click layer outside the drawer restores
 *    scrim-tap dismissal with drag gestures disabled. The host owns the
 *    intended open/closed state in [HomeScreenState.drawerVisible]; the drawer
 *    state follows that value in one direction and a scrim tap is reported
 *    back through [HomeScreenCallbacks.onDrawerDismissRequest].
 *
 * Insets boundary: this screen does not add or consume window insets (no
 * systemBarsPadding / imePadding / fitsSystemWindows). The host keeps the
 * legacy single owner: pad android.R.id.content once for system bars, display
 * cutout and max(systemBars.bottom, ime.bottom) before hosting Compose. If the
 * drawer itself needs extra padding (legacy conversation_drawer used
 * fitsSystemWindows="true"), pass it through [drawerContentPadding]; leave it
 * empty when the root already applies those insets to avoid double padding.
 *
 * Drawer container boundary: the default drawer uses ModalNavigationDrawer
 * with full-screen drag gestures disabled, matching the legacy hamburger-only
 * opening comment and avoiding horizontal-drag conflicts with the chat list.
 * Back-key handling remains host-owned (OnBackPressedCallback in MainActivity)
 * because no BackHandler / activity-compose dependency is added. For a custom
 * drawer container, host this screen inside it and pass
 * renderDrawerOverlay = false, composing HomeDrawer(state.drawer,
 * callbacks.drawer) as the 304dp drawer child instead.
 *
 * Business and wiring boundary: state, sending, model selection, connectors,
 * persistence, image/generation jobs and scroll policy stay in MainActivity and
 * the existing coordinators. The host owns the chat list integration:
 * - Create [HomeChatListState] and call setConversationListToken() when
 *   switching conversations or reloading history.
 * - Create [HomeChatScrollController] and build HomeChatListState with
 *   onStreamingRender = { scrollController.followStreamingIfAtBottom() }, then
 *   pass it as [scrollController] so HomeScreen attaches/detaches it for this
 *   composition. If [scrollController] is null a controller is remembered and
 *   attached internally, but that controller is not visible to the host, so
 *   streaming follow-bottom must be wired through [scrollController] in normal
 *   host integration.
 * - Markwon instances are created by the host and passed to the chat list.
 * - [inputBarController] implements ChatInputPort. Pass the host's controller
 *   when coordinators read/write composer text; the default only supports
 *   focus/keyboard control with no text backing.
 * - The Column reserves the input bar's height below the list, so the legacy
 *   recyclerChat.paddingBottom = cardInputBar.height workaround is not needed.
 *   [chatListContentPadding] is available if the host needs extra list padding;
 *   onBarHeightChanged remains forwarded to the host through callbacks.input.
 */
@Composable
internal fun HomeScreen(
    state: HomeScreenState,
    callbacks: HomeScreenCallbacks,
    chatListState: HomeChatListState,
    markwon: Markwon,
    modifier: Modifier = Modifier,
    streamingMarkwon: Markwon = markwon,
    chatListCallbacks: HomeChatListCallbacks = HomeChatListCallbacks(),
    listState: LazyListState = rememberLazyListState(),
    scrollController: HomeChatScrollController? = null,
    isHostAlive: () -> Boolean = { true },
    chatListContentPadding: PaddingValues = PaddingValues(),
    inputBarController: HomeInputBarController = rememberHomeInputBarController(),
    holdToTalkLevel: State<Float> = remember { mutableFloatStateOf(0f) },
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
        val loadingMessage = state.loading.message
            ?: stringResource(R.string.status_loading)
        val drawerState = rememberDrawerState(
            initialValue = if (state.drawerVisible) DrawerValue.Open else DrawerValue.Closed
        )
        LaunchedEffect(state.drawerVisible) {
            if (state.drawerVisible) drawerState.open() else drawerState.close()
        }

        val content: @Composable () -> Unit = {
            Box(
                modifier = modifier
                    .fillMaxSize()
                    .background(colorResource(R.color.background)),
            ) {
                Column(
                    modifier = Modifier
                        .align(Alignment.TopCenter)
                        .fillMaxHeight()
                        .widthIn(max = HomeContentMaxWidth)
                        .fillMaxWidth(),
                ) {
                    HomeTopChrome(
                        state = state.topChrome,
                        callbacks = callbacks.topChrome,
                        modifier = Modifier.fillMaxWidth(),
                    )
                    HomeChatList(
                        state = chatListState,
                        markwon = markwon,
                        streamingMarkwon = streamingMarkwon,
                        callbacks = chatListCallbacks,
                        modifier = Modifier
                            .weight(1f)
                            .fillMaxWidth()
                            .homeChatScrollTouch(resolvedScrollController),
                        listState = listState,
                        contentPadding = chatListContentPadding,
                    )
                    HomeInputBar(
                        state = state.inputBar,
                        callbacks = callbacks.input,
                        modifier = Modifier.fillMaxWidth(),
                        controller = inputBarController,
                        holdToTalkLevel = holdToTalkLevel,
                    )
                }

                HomeLoadingOverlay(
                    visible = state.loading.visible,
                    modifier = Modifier.fillMaxSize(),
                    message = loadingMessage,
                )
            }
        }

        if (renderDrawerOverlay) {
            Box(modifier = Modifier.fillMaxSize()) {
                ModalNavigationDrawer(
                    drawerState = drawerState,
                    gesturesEnabled = false,
                    scrimColor = HomeDrawerScrimColor,
                    drawerContent = {
                        ModalDrawerSheet(
                            modifier = Modifier
                                .fillMaxHeight()
                                .width(HomeDrawerWidth),
                            drawerShape = RectangleShape,
                            drawerContainerColor = colorResource(R.color.settings_card_surface),
                            windowInsets = WindowInsets(0, 0, 0, 0),
                        ) {
                            HomeDrawer(
                                state = state.drawer,
                                callbacks = callbacks.drawer,
                                modifier = Modifier.fillMaxHeight(),
                                contentPadding = drawerContentPadding,
                            )
                        }
                    },
                    content = content,
                )
                // ModalNavigationDrawer disables scrim-click dismissal together
                // with drag gestures; keep the legacy scrim tap closing the
                // drawer without re-enabling full-screen horizontal drags. The
                // tap is forwarded to the host so all close requests change the
                // single drawer state that the animation follows.
                if (drawerState.targetValue == DrawerValue.Open ||
                    drawerState.currentValue == DrawerValue.Open
                ) {
                    Box(
                        modifier = Modifier
                            .fillMaxSize()
                            .padding(start = HomeDrawerWidth)
                            .clickable(
                                interactionSource = remember { MutableInteractionSource() },
                                indication = null,
                                onClickLabel = stringResource(R.string.sheet_close),
                                onClick = callbacks.onDrawerDismissRequest,
                            ),
                    )
                }
            }
        } else {
            content()
        }
    }
}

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
