package com.mobiinfer.demo.ui.home

import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.view.View
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.interaction.DragInteraction
import androidx.compose.foundation.lazy.LazyListLayoutInfo
import androidx.compose.foundation.lazy.LazyListState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.snapshotFlow
import androidx.compose.ui.Modifier
import androidx.compose.ui.input.pointer.PointerEventPass
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalView
import androidx.core.view.OneShotPreDrawListener
import androidx.core.view.doOnPreDraw
import androidx.recyclerview.widget.RecyclerView
import com.mobiinfer.demo.ChatScrollAnchorController
import com.mobiinfer.demo.StreamingBottomAnchor
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.yield

/**
 * Compose counterpart of [ChatScrollAnchorController] + [StreamingBottomAnchor]
 * for the homepage chat `LazyColumn`.
 *
 * The pure pieces are reused unchanged:
 * - [ChatScrollAnchorController.AutoFollowStateMachine] owns every auto-follow
 *   transition (touch hold, upward drag lock, downward return, new-turn reset).
 * - [StreamingBottomAnchor] owns the bounded post-commit settle window
 *   (600 ms / 16 pins by default) and its geometry change detection.
 *
 * Only the RecyclerView-facing parts are replaced with Compose equivalents:
 *
 * Legacy behavior -> Compose behavior:
 * - `RecyclerView.addOnScrollListener` -> `snapshotFlow` over
 *   [LazyListState.isScrollInProgress], [LazyListState.canScrollForward],
 *   `firstVisibleItemIndex` and `firstVisibleItemScrollOffset`. Compose has no
 *   `onScrolled(dx, dy)` callback, so direction is inferred from the anchor pair
 *   (`dy > 0` means scrolled toward the newest/bottom content, matching the
 *   legacy sign convention). `DRAGGING` is synthesized while
 *   `isScrollInProgress && pointerDown`, `SETTLING` while scrolling without a
 *   pointer (fling/accessibility/other callers), otherwise `IDLE`.
 * - `ACTION_DOWN` / `ACTION_UP` / `ACTION_CANCEL` in an item touch listener ->
 *   [homeChatScrollTouch] pointer modifier (Initial pass, non-consuming). The
 *   modifier callbacks update the reused state machine and cancel pending
 *   pre-draw/settle work exactly like the old `onInterceptTouchEvent` path.
 * - `recyclerChat.scrollState == IDLE` in `canAutoPin` ->
 *   `!listState.isScrollInProgress` (plus the state machine's touch flag), so
 *   programmatic corrections do not masquerade as user scrolls.
 * - `recyclerChat.scrollBy(0, delta)` for a laid-out last item ->
 *   `LazyListState.dispatchRawDelta(delta.toFloat())`. `dispatchRawDelta` is
 *   synchronous on the main thread and, like `RecyclerView.scrollBy` during an
 *   idle state, does not flip `isScrollInProgress`; the auto-follow state
 *   machine therefore still sees that correction as a synthetic IDLE pass.
 *   Delta is measured in item-offset coordinates:
 *   `lastItem.offset + lastItem.size` vs
 *   `viewportEndOffset - afterContentPadding`.
 * - `recyclerChat.scrollToPosition(lastPos)` when the last item is not laid out
 *   -> `LazyListState.requestScrollToItem(lastPos, 0)`. LazyList's end-gap
 *   scroll-back fills the viewport above the last item, mirroring
 *   LinearLayoutManager's `fixLayoutEndGap`; an item taller than the viewport
 *   still anchors at the start, as the old fallback did.
 * - `recyclerChat.doOnPreDraw { ... }` for streaming -> a one-shot
 *   `doOnPreDraw` on the Compose host view supplied by
 *   [rememberHomeChatScrollController] (`LocalView.current`). Manual
 *   [attach] without `preDrawHost` falls back to the next layout observation /
 *   frame and can therefore be one frame later.
 * - `recyclerChat.addOnLayoutChangeListener` for the settle window ->
 *   `snapshotFlow { listState.layoutInfo }` plus explicit
 *   [onContentLayoutChanged] for Markwon/AndroidView layout callbacks.
 *   Desktop geometry maps as: `viewportSize.height` -> RecyclerView height,
 *   `beforeContentPadding` / `afterContentPadding` -> `paddingTop` /
 *   `paddingBottom`, last visible item `size` -> decorated last item span.
 * - `ListAdapter.submitList(snapshot) { ... }` callback ->
 *   [beginListOperation] / [onListOperationCompleted] (or the combined
 *   [submitCompletedStreamList]). Call the completion hook as soon as the
 *   Compose list state has been committed, before waiting for the next frame,
 *   so the settle window arms at the same point as the old callback.
 * - `View.post` for [scrollToBottom] -> a main-dispatcher coroutine that
 *   `yield()`s once before pinning.
 *
 * Caller guarantees required on the Compose side:
 * - Use stable, unique `key`s for every chat item so list updates preserve item
 *   identity/anchor instead of recreating rows.
 * - Apply [homeChatScrollTouch] to the `LazyColumn` (or an ancestor above all
 *   items), before any consuming pointer input; do not apply it inside an
 *   individual item. The modifier observes the Initial pointer pass without
 *   consuming, so text selection and nested scrolling keep working.
 * - Pass an `itemCountProvider` that returns the committed list size. Old code
 *   read the current item count synchronously; `layoutInfo.totalItemsCount`
 *   only reflects the last measure pass and can lag a just-committed list, so
 *   the default provider is only a fallback. The provider's index space must
 *   match the LazyColumn item indices (no extra leading/trailing synthetic
 *   items, or include them in the count).
 * - Commit list state before calling [scrollToBottom]/[followStreamingIfAtBottom]
 *   (or call [onListOperationCompleted] immediately after the state write).
 *   For asynchronous list commits use [beginListOperation] before the write
 *   and [onListOperationCompleted] from the actual commit point.
 * - Use `LazyColumn(contentPadding = ...)` for the input bar/inset bottom
 *   padding (the equivalent of the old `recyclerChat.paddingBottom`). If padding
 *   is applied outside the list instead, the layout observer still detects the
 *   viewport-size change, but padding fields stay zero.
 * - Use a normal top-to-bottom list (`reverseLayout = false`); the old
 *   RecyclerView list was not reversed and the pixel geometry formulas here
 *   assume the same orientation.
 * - Markwon/AndroidView asynchronous measurement must be reflected in Compose
 *   layout (wrap-content height / state-driven height) so LazyList remeasures
 *   and `layoutInfo` changes. Call [onContentLayoutChanged] after a Markwon or
 *   AndroidView layout pass that may not have produced a new `layoutInfo`; it
 *   re-evaluates the settle window and pending streaming pin without forcing a
 *   synchronous scroll inside that layout pass.
 *
 * Known differences from the RecyclerView implementation:
 * - Direction inference from `firstVisibleItemIndex`/`firstVisibleItemScrollOffset`
 *   cannot distinguish a user delta from an anchor shift caused by same-frame
 *   item resizing; the legacy `onScrolled(dy)` also saw framework scroll
 *   callbacks only, so streaming-growth frames during an active fling may
 *   occasionally report an extra direction signal. Idle layout growth is
 *   ignored exactly as before.
 * - Compose has no `onRequestDisallowInterceptTouchEvent` hook. The old code
 *   released its touch hold when a child (e.g., text selection) disallowed
 *   interception because RecyclerView would stop receiving `ACTION_UP`. The
 *   Compose Initial-pass observer reliably receives pointer up/cancel, so the
 *   touch hold stays set until all pointers are up/cancel; during text
 *   selection auto-follow remains suspended until release rather than being
 *   re-enabled early.
 * - A new-item correction via `requestScrollToItem` (or a correction that makes
 *   LazyList remeasure unseen items) can be applied on the next LazyList
 *   measure pass instead of RecyclerView's immediate child offset adjustment;
 *   the result is the same bottom alignment, potentially one frame later.
 * - Prefetched/beyond-bounds items are intentionally absent from
 *   `layoutInfo.visibleItemsInfo`; they are treated as unlaid-out and go through
 *   the `requestScrollToItem` fallback rather than contributing pixel geometry.
 */
class HomeChatScrollController(
    private val isHostAlive: () -> Boolean = { true },
) {
    // Both pure helpers are reused unchanged. AutoFollowStateMachine keys on
    // RecyclerView's scroll-state constants (0/1/2); this controller maps
    // Compose scroll activity onto those constants and never touches a
    // RecyclerView instance.
    private val followState = ChatScrollAnchorController.AutoFollowStateMachine()
    private val bottomSettleAnchor = StreamingBottomAnchor()

    private var listState: LazyListState? = null
    private var hostScope: CoroutineScope? = null
    private var controllerScope: CoroutineScope? = null
    private var attachJob: Job? = null
    private var preDrawHost: View? = null
    private var itemCountProvider: (() -> Int)? = null
    private var isAttached: Boolean = false

    private var currentScrollState: Int = RecyclerView.SCROLL_STATE_IDLE
    private var lastScrollAnchor: ChatScrollAnchor? = null
    private var isPointerDown: Boolean = false
    private var dragInteractionActive: Boolean = false
    private var scrollEndCheckJob: Job? = null

    private var streamingPinPending: Boolean = false
    private var streamingPreDraw: OneShotPreDrawListener? = null
    private var streamingFallbackJob: Job? = null

    private var bottomSettlePinPosted: Boolean = false
    private var bottomSettlePinJob: Job? = null
    private var bottomSettleTimeoutJob: Job? = null

    private var pendingScrollToBottomJob: Job? = null

    private val mainHandler: Handler by lazy { Handler(Looper.getMainLooper()) }

    val autoFollowStreaming: Boolean
        get() = followState.autoFollow

    /**
     * Attaches this controller to [listState].
     *
     * Must be called on the main thread (typically from `DisposableEffect`).
     * Call [detach] from the matching `onDispose`. Calling attach again while
     * attached to the same [listState] only refreshes the providers.
     *
     * @param preDrawHost Compose host view used for the one-shot pre-draw
     *   streaming pin. Pass `LocalView.current`; when null the controller falls
     *   back to layout observation plus a frame delay.
     * @param itemCountProvider Committed list item count. Defaults to
     *   `listState.layoutInfo.totalItemsCount`, which can lag a just-submitted
     *   tail item; callers should pass the real committed list size.
     */
    fun attach(
        listState: LazyListState,
        scope: CoroutineScope,
        preDrawHost: View? = null,
        itemCountProvider: () -> Int = { listState.layoutInfo.totalItemsCount },
    ) {
        requireMainThread("attach")
        if (isAttached && this.listState === listState && hostScope === scope) {
            this.preDrawHost = preDrawHost
            this.itemCountProvider = itemCountProvider
            return
        }
        detachInternal()
        this.listState = listState
        this.hostScope = scope
        this.preDrawHost = preDrawHost
        this.itemCountProvider = itemCountProvider
        val controllerScope = CoroutineScope(
            scope.coroutineContext + SupervisorJob(scope.coroutineContext[Job]) + Dispatchers.Main.immediate,
        )
        this.attachJob = controllerScope.coroutineContext[Job]
        this.controllerScope = controllerScope
        followState.resetForNewOutgoingTurn()
        currentScrollState = RecyclerView.SCROLL_STATE_IDLE
        lastScrollAnchor = null
        isPointerDown = false
        dragInteractionActive = false
        scrollEndCheckJob = null
        streamingPinPending = false
        bottomSettlePinPosted = false
        isAttached = true
        launchObservers(controllerScope, listState)
    }

    /**
     * Detaches observers, cancels controller jobs and disarms any pending
     * pre-draw/settle work. Must be called on the main thread.
     */
    fun detach() {
        requireMainThread("detach")
        detachInternal()
    }

    private fun detachInternal() {
        cancelInternal()
        attachJob?.cancel()
        attachJob = null
        controllerScope = null
        hostScope = null
        listState = null
        preDrawHost = null
        itemCountProvider = null
        isAttached = false
        lastScrollAnchor = null
        currentScrollState = RecyclerView.SCROLL_STATE_IDLE
        isPointerDown = false
        dragInteractionActive = false
        scrollEndCheckJob = null
        followState.resetForNewOutgoingTurn()
    }

    /** Mirrors the legacy touch-listener state update for a pointer down. */
    fun onTouchDown() {
        runOnMain {
            isPointerDown = true
            followState.onTouchDown()
            // Cancel pending pre-draw/settle immediately so streaming tokens
            // never pull the list under a finger.
            cancelInternal()
        }
    }

    /** Mirrors the legacy ACTION_UP / ACTION_CANCEL / disallow-intercept path. */
    fun onTouchUpOrCancel() {
        runOnMain {
            isPointerDown = false
            followState.onTouchUpOrCancel()
        }
    }

    /** Mirrors the legacy provider: no list is treated as at the bottom. */
    fun isChatAtBottom(): Boolean {
        val state = listState ?: return true
        return !state.canScrollForward
    }

    /**
     * Auto-scroll used by the streaming path. Schedules one pre-draw pin only
     * when auto-follow is engaged, the user is not touching and no user scroll
     * is in progress. Duplicate calls while one pin is pending are ignored,
     * matching the legacy `streamingScroll != null` guard.
     */
    fun followStreamingIfAtBottom() {
        runOnMain {
            if (!isAttached || !isHostAlive()) return@runOnMain
            val state = listState ?: return@runOnMain
            if (!canAutoPinNow(state) || streamingPinPending) return@runOnMain
            streamingPinPending = true
            val host = preDrawHost
            if (host != null && host.isAttachedToWindow) {
                streamingPreDraw = host.doOnPreDraw {
                    streamingPreDraw = null
                    if (streamingPinPending) {
                        streamingPinPending = false
                        pinChatToBottomNowInternal(onlyIfFollowing = true)
                    }
                }
            } else {
                scheduleFallbackStreamingPin()
            }
        }
    }

    /**
     * Immediate main-thread bottom pin. [onlyIfFollowing] is checked at call
     * time against the live auto-follow/touch/scroll state, mirroring the
     * legacy `canAutoPin(scrollState)` check.
     */
    fun pinChatToBottomNow(onlyIfFollowing: Boolean) {
        runOnMain { pinChatToBottomNowInternal(onlyIfFollowing) }
    }

    private fun pinChatToBottomNowInternal(onlyIfFollowing: Boolean) {
        if (!isHostAlive()) return
        if (!isAttached) return
        val state = listState ?: return
        if (onlyIfFollowing && !canAutoPinNow(state)) return
        val itemCount = currentItemCount(state)
        if (itemCount <= 0) return
        val lastPos = itemCount - 1
        val layout = state.layoutInfo
        val lastItem = layout.visibleItemsInfo.lastOrNull { it.index == lastPos }
        if (lastItem != null) {
            val viewportBottom = layout.viewportEndOffset - layout.afterContentPadding
            val bottom = lastItem.offset + lastItem.size
            val delta = bottom - viewportBottom
            if (delta > 0) {
                state.dispatchRawDelta(delta.toFloat())
            }
        } else {
            // Last item is not laid out (newly committed tail or prefetched but
            // outside visibleItemsInfo): mirror RecyclerView.scrollToPosition.
            // LazyList scrolls back to fill the viewport above the last item,
            // so this lands on the bottom when there are enough preceding items.
            state.requestScrollToItem(lastPos, 0)
        }
    }

    /**
     * Mirrors `recyclerChat.post { pinChatToBottomNow(onlyIfFollowing = false) }`.
     * Ignores following/touch state, matching the old explicit callers.
     */
    fun scrollToBottom() {
        runOnMain {
            if (!isHostAlive()) return@runOnMain
            val state = listState ?: return@runOnMain
            val scope = controllerScope ?: return@runOnMain
            pendingScrollToBottomJob?.cancel()
            pendingScrollToBottomJob = scope.launch {
                // Equivalent to View.post: let the current frame/call stack finish.
                yield()
                if (isAttached && isHostAlive() &&
                    this@HomeChatScrollController.listState === state
                ) {
                    pinChatToBottomNowInternal(onlyIfFollowing = false)
                }
            }
        }
    }

    /** Mirrors `cancel() + resetForNewOutgoingTurn()` on the legacy controller. */
    fun resetForNewOutgoingTurn() {
        runOnMain {
            cancelInternal()
            followState.resetForNewOutgoingTurn()
        }
    }

    /**
     * Mirrors `ChatScrollAnchorController.cancel()`: invalidates pending
     * settle commits, disarms the settle window and drops any pre-draw streaming
     * pin. Does not cancel an explicit [scrollToBottom] post, matching old code.
     */
    fun cancel() {
        runOnMain { cancelInternal() }
    }

    private fun cancelInternal() {
        streamingPinPending = false
        streamingPreDraw?.removeListener()
        streamingPreDraw = null
        streamingFallbackJob?.cancel()
        streamingFallbackJob = null
        bottomSettleAnchor.cancel()
        detachBottomSettleObservers()
    }

    /**
     * Starts a completed-stream list operation and reserves a settle-window
     * generation token. Cancels any previously armed settle window/observers.
     * Must be called on the main thread before writing the committed list to
     * Compose state. Pair with [onListOperationCompleted].
     */
    fun beginListOperation(shouldFollowBottom: Boolean = autoFollowStreaming): Long {
        requireMainThread("beginListOperation")
        val token = bottomSettleAnchor.beginPendingCommit(shouldFollowBottom)
        detachBottomSettleObservers()
        return token
    }

    /**
     * Compose equivalent of the `ListAdapter.submitList` commit callback.
     * Call after the list state write has been applied (or from the commit
     * callback/SideEffect that corresponds to it). Arms the bounded settle
     * window when the token is still current and auto-follow is engaged, then
     * schedules the streaming/follow pin.
     */
    fun onListOperationCompleted(token: Long) {
        runOnMain {
            if (!isAttached || !isHostAlive()) return@runOnMain
            if (listState == null) return@runOnMain
            if (bottomSettleAnchor.onCommit(token, SystemClock.uptimeMillis(), autoFollowStreaming)) {
                attachBottomSettleObservers(token)
                followStreamingIfAtBottom()
            }
        }
    }

    /**
     * Convenience wrapper for a synchronously committed Compose list update:
     * begins the operation, invokes [submit], then completes it immediately
     * after the state write. Use [beginListOperation] / [onListOperationCompleted]
     * directly when the state write is asynchronous.
     */
    fun submitCompletedStreamList(
        shouldFollowBottom: Boolean = autoFollowStreaming,
        submit: () -> Unit,
    ) {
        val token = beginListOperation(shouldFollowBottom)
        submit()
        onListOperationCompleted(token)
    }

    /**
     * Notifies the controller after a Markwon/AndroidView layout pass (for
     * example, a table or metrics row finishing measurement) that may not have
     * emitted a new Compose `layoutInfo`. Intended for main-thread callbacks;
     * off-main calls are posted to the main thread. Evaluation is safe during
     * a layout callback; any pin is posted to the next main-loop turn.
     */
    fun onContentLayoutChanged() {
        runOnMain {
            if (!isAttached || !isHostAlive()) return@runOnMain
            val state = listState ?: return@runOnMain
            if (bottomSettleAnchor.isArmed) {
                evaluateBottomSettle(state, state.layoutInfo)
            }
            if (streamingPinPending && !isPreDrawScheduled()) {
                postStreamingPinFallback(waitForFrame = false)
            }
        }
    }

    // ------------------------------------------------------------ observers

    private fun launchObservers(scope: CoroutineScope, state: LazyListState) {
        // Run snapshotFlow collectors on non-immediate Dispatchers.Main so
        // snapshot notifications emitted during AndroidComposeView.onMeasure
        // never re-enter measure/layout synchronously.
        scope.launch(Dispatchers.Main) {
            snapshotFlow {
                ChatScrollSignal(
                    isScrollInProgress = state.isScrollInProgress,
                    canScrollForward = state.canScrollForward,
                    firstVisibleItemIndex = state.firstVisibleItemIndex,
                    firstVisibleItemScrollOffset = state.firstVisibleItemScrollOffset,
                )
            }.collect { signal ->
                handleScrollSignal(state, signal)
            }
        }
        scope.launch {
            state.interactionSource.interactions.collect { interaction ->
                when (interaction) {
                    is DragInteraction.Start -> handleDragStarted(state)
                    is DragInteraction.Stop, is DragInteraction.Cancel -> handleDragEnded(state)
                    else -> Unit
                }
            }
        }
        scope.launch(Dispatchers.Main) {
            snapshotFlow { state.layoutInfo }.collect { layout ->
                handleLayoutInfo(state, layout)
            }
        }
    }

    private fun handleScrollSignal(state: LazyListState, signal: ChatScrollSignal) {
        if (!isAttached || listState !== state) return
        val atBottom = !signal.canScrollForward
        val desiredState = when {
            !signal.isScrollInProgress -> RecyclerView.SCROLL_STATE_IDLE
            // Use actual pointer/drag state for drag classification so
            // resetForNewOutgoingTurn clearing the state machine's touch flag
            // does not misclassify an ongoing gesture as SETTLING.
            dragInteractionActive || isPointerDown || followState.isTouchDown ->
                RecyclerView.SCROLL_STATE_DRAGGING
            else -> RecyclerView.SCROLL_STATE_SETTLING
        }
        val previousAnchor = lastScrollAnchor
        val anchor = ChatScrollAnchor(
            index = signal.firstVisibleItemIndex,
            offset = signal.firstVisibleItemScrollOffset,
        )
        lastScrollAnchor = anchor
        val dy = if (previousAnchor == null) 0 else directionDy(previousAnchor, anchor)
        val previousState = currentScrollState
        if (desiredState == RecyclerView.SCROLL_STATE_SETTLING ||
            desiredState == RecyclerView.SCROLL_STATE_IDLE
        ) {
            // The snapshot observer owns SETTLING/IDLE from here; stop the
            // post-drag fallback polling loop (if any).
            scrollEndCheckJob?.cancel()
            scrollEndCheckJob = null
        }

        if (previousState == desiredState) {
            if (desiredState != RecyclerView.SCROLL_STATE_IDLE && dy != 0) {
                followState.onScrolled(desiredState, dy, atBottom)
            }
            return
        }

        // Legacy onScrollStateChanged cancels pending pre-draw/settle work on
        // every DRAGGING/SETTLING transition.
        if (desiredState == RecyclerView.SCROLL_STATE_DRAGGING ||
            desiredState == RecyclerView.SCROLL_STATE_SETTLING
        ) {
            cancelInternal()
        }

        if (previousState != RecyclerView.SCROLL_STATE_IDLE &&
            desiredState == RecyclerView.SCROLL_STATE_IDLE
        ) {
            // Final delta belongs to the ending drag/fling state; process it
            // before the IDLE transition, matching RecyclerView's callback order.
            if (dy != 0) followState.onScrolled(previousState, dy, atBottom)
            currentScrollState = RecyclerView.SCROLL_STATE_IDLE
            followState.onScrollStateChanged(RecyclerView.SCROLL_STATE_IDLE, atBottom)
        } else {
            currentScrollState = desiredState
            followState.onScrollStateChanged(desiredState, atBottom)
            if (desiredState != RecyclerView.SCROLL_STATE_IDLE && dy != 0) {
                followState.onScrolled(desiredState, dy, atBottom)
            }
        }
    }

    /**
     * DragInteraction.Start fires reliably once scroll slop is crossed, even if
     * snapshotFlow conflates the matching isScrollInProgress transition. Handle
     * the DRAGGING state transition here so a quick drag can never be missed.
     */
    private fun handleDragStarted(state: LazyListState) {
        if (!isAttached || listState !== state) return
        dragInteractionActive = true
        scrollEndCheckJob?.cancel()
        scrollEndCheckJob = null
        val previousAnchor = lastScrollAnchor
        val anchor = ChatScrollAnchor(
            index = state.firstVisibleItemIndex,
            offset = state.firstVisibleItemScrollOffset,
        )
        lastScrollAnchor = anchor
        val dy = if (previousAnchor == null) 0 else directionDy(previousAnchor, anchor)
        val atBottom = !state.canScrollForward
        val previousState = currentScrollState
        if (previousState == RecyclerView.SCROLL_STATE_DRAGGING) {
            if (dy != 0) followState.onScrolled(RecyclerView.SCROLL_STATE_DRAGGING, dy, atBottom)
            return
        }
        cancelInternal()
        currentScrollState = RecyclerView.SCROLL_STATE_DRAGGING
        followState.onScrollStateChanged(RecyclerView.SCROLL_STATE_DRAGGING, atBottom)
        if (dy != 0) followState.onScrolled(RecyclerView.SCROLL_STATE_DRAGGING, dy, atBottom)
    }

    /**
     * DragInteraction.Stop is emitted on release before a fling finishes.
     * Wait until isScrollInProgress clears (or a fling's own layout observations
     * drive SETTLING) and finalize DRAGGING -> IDLE if snapshotFlow missed the
     * final boolean change (e.g., a drag that did not move any pixels).
     */
    private fun handleDragEnded(state: LazyListState) {
        if (!isAttached || listState !== state) return
        dragInteractionActive = false
        val scope = controllerScope ?: return
        scrollEndCheckJob?.cancel()
        scrollEndCheckJob = scope.launch {
            yield()
            while (isAttached && listState === state &&
                !dragInteractionActive && state.isScrollInProgress
            ) {
                delay(16L)
            }
            if (isAttached && listState === state && !dragInteractionActive) {
                finishUserScrollIfNeeded(state)
            }
        }
    }

    private fun finishUserScrollIfNeeded(state: LazyListState) {
        if (!isAttached || listState !== state) return
        if (dragInteractionActive || state.isScrollInProgress) return
        val previousState = currentScrollState
        if (previousState == RecyclerView.SCROLL_STATE_IDLE) return
        val previousAnchor = lastScrollAnchor
        val anchor = ChatScrollAnchor(
            index = state.firstVisibleItemIndex,
            offset = state.firstVisibleItemScrollOffset,
        )
        lastScrollAnchor = anchor
        val dy = if (previousAnchor == null) 0 else directionDy(previousAnchor, anchor)
        val atBottom = !state.canScrollForward
        if (dy != 0) followState.onScrolled(previousState, dy, atBottom)
        currentScrollState = RecyclerView.SCROLL_STATE_IDLE
        followState.onScrollStateChanged(RecyclerView.SCROLL_STATE_IDLE, atBottom)
    }

    private fun handleLayoutInfo(state: LazyListState, layout: LazyListLayoutInfo) {
        if (!isAttached || listState !== state) return
        if (bottomSettleAnchor.isArmed) {
            evaluateBottomSettle(state, layout)
        }
        if (streamingPinPending && !isPreDrawScheduled()) {
            // Defer to the next main-loop turn so dispatchRawDelta never
            // re-enters an in-progress measure/layout pass.
            postStreamingPinFallback(waitForFrame = false)
        }
    }

    private fun isPreDrawScheduled(): Boolean =
        streamingPreDraw != null && preDrawHost?.isAttachedToWindow == true

    private fun evaluateBottomSettle(state: LazyListState, layout: LazyListLayoutInfo) {
        if (!bottomSettleAnchor.isArmed) return
        val itemCount = currentItemCount(state)
        val lastItemHeight = if (itemCount > 0) {
            layout.visibleItemsInfo.lastOrNull { it.index == itemCount - 1 }?.size ?: 0
        } else {
            0
        }
        val action = bottomSettleAnchor.onLayoutChanged(
            nowMs = SystemClock.uptimeMillis(),
            autoFollow = autoFollowStreaming && !followState.isTouchDown,
            itemCount = itemCount,
            lastItemHeight = lastItemHeight,
            recyclerHeight = layout.viewportSize.height,
            paddingTop = layout.beforeContentPadding,
            paddingBottom = layout.afterContentPadding,
            canScrollDown = state.canScrollForward,
        )
        when (action) {
            StreamingBottomAnchor.LayoutAction.PIN_BOTTOM -> postBottomSettlePin()
            StreamingBottomAnchor.LayoutAction.DISARM -> detachBottomSettleObservers()
            StreamingBottomAnchor.LayoutAction.NONE -> Unit
        }
    }

    // ------------------------------------------------------- settle/pre-draw

    private fun attachBottomSettleObservers(token: Long) {
        val scope = controllerScope ?: return
        bottomSettleTimeoutJob?.cancel()
        bottomSettleTimeoutJob = scope.launch {
            delay(StreamingBottomAnchor.DEFAULT_SETTLE_WINDOW_MS)
            if (bottomSettleAnchor.onTimeout(token)) {
                bottomSettleTimeoutJob = null
                detachBottomSettleObservers()
            }
        }
    }

    private fun detachBottomSettleObservers() {
        // The long-lived layout observer stays attached but does no settle work
        // while StreamingBottomAnchor is disarmed, matching the old detached
        // OnLayoutChangeListener semantics.
        bottomSettleTimeoutJob?.cancel()
        bottomSettleTimeoutJob = null
        bottomSettlePinJob?.cancel()
        bottomSettlePinJob = null
        bottomSettlePinPosted = false
    }

    private fun postBottomSettlePin() {
        if (bottomSettlePinPosted) return
        val scope = controllerScope ?: return
        bottomSettlePinPosted = true
        bottomSettlePinJob = scope.launch {
            try {
                yield()
                bottomSettlePinPosted = false
                if (isAttached && isHostAlive() && bottomSettleAnchor.isArmed) {
                    pinChatToBottomNowInternal(onlyIfFollowing = true)
                }
            } finally {
                bottomSettlePinPosted = false
            }
        }
    }

    private fun scheduleFallbackStreamingPin() {
        postStreamingPinFallback(waitForFrame = true)
    }

    private fun postStreamingPinFallback(waitForFrame: Boolean) {
        val scope = controllerScope ?: return
        streamingFallbackJob?.cancel()
        streamingFallbackJob = scope.launch {
            if (waitForFrame) {
                // Let Compose remeasure the streamed item before falling back.
                delay(16L)
            }
            yield()
            if (streamingPinPending && isAttached && isHostAlive()) {
                streamingPinPending = false
                pinChatToBottomNowInternal(onlyIfFollowing = true)
            }
        }
    }

    // -------------------------------------------------------------- helpers

    private fun canAutoPinNow(state: LazyListState): Boolean =
        followState.autoFollow && !followState.isTouchDown && !state.isScrollInProgress

    private fun currentItemCount(state: LazyListState): Int =
        itemCountProvider?.invoke()?.coerceAtLeast(0)
            ?: state.layoutInfo.totalItemsCount.coerceAtLeast(0)

    private fun directionDy(previous: ChatScrollAnchor, current: ChatScrollAnchor): Int = when {
        current.index > previous.index -> 1
        current.index < previous.index -> -1
        current.offset > previous.offset -> 1
        current.offset < previous.offset -> -1
        else -> 0
    }

    private fun requireMainThread(method: String) {
        check(Looper.myLooper() == Looper.getMainLooper()) {
            "HomeChatScrollController.$method must be called on the main thread"
        }
    }

    private fun runOnMain(block: () -> Unit) {
        if (Looper.myLooper() == Looper.getMainLooper()) {
            block()
        } else {
            mainHandler.post(block)
        }
    }

    private data class ChatScrollAnchor(
        val index: Int,
        val offset: Int,
    )

    private data class ChatScrollSignal(
        val isScrollInProgress: Boolean,
        val canScrollForward: Boolean,
        val firstVisibleItemIndex: Int,
        val firstVisibleItemScrollOffset: Int,
    )
}

/**
 * Non-consuming pointer observer for [HomeChatScrollController].
 *
 * Apply this to the `LazyColumn` (or an ancestor of it), not to an individual
 * item. It observes the Initial pointer pass so every finger down/up/cancel is
 * seen even when a child consumes the gesture (selectable text, nested scroll),
 * and returns without consuming so selection and scrolling are unaffected.
 */
fun Modifier.homeChatScrollTouch(
    controller: HomeChatScrollController,
): Modifier = pointerInput(controller) {
    awaitEachGesture {
        awaitFirstDown(
            requireUnconsumed = false,
            pass = PointerEventPass.Initial,
        )
        controller.onTouchDown()
        try {
            var event = awaitPointerEvent(PointerEventPass.Initial)
            while (event.changes.any { it.pressed }) {
                event = awaitPointerEvent(PointerEventPass.Initial)
            }
        } finally {
            controller.onTouchUpOrCancel()
        }
    }
}

/**
 * Creates and attaches a [HomeChatScrollController] for the composition's
 * [LazyListState]. The attached scope is cancelled by [HomeChatScrollController.detach]
 * when the composition leaves, and the host view is used for the one-shot
 * pre-draw streaming pin.
 *
 * @param itemCountProvider Committed chat item count in the same index space as
 *   the `LazyColumn` items. Strongly recommended: pass the message/snapshot
 *   list size; the default only sees the last measured `layoutInfo` count.
 */
@Composable
fun rememberHomeChatScrollController(
    listState: LazyListState,
    itemCountProvider: () -> Int = { listState.layoutInfo.totalItemsCount },
    isHostAlive: () -> Boolean = { true },
): HomeChatScrollController {
    val view = LocalView.current
    val scope = rememberCoroutineScope()
    val itemCountState = rememberUpdatedState(itemCountProvider)
    val hostAliveState = rememberUpdatedState(isHostAlive)
    val controller = remember(listState) {
        HomeChatScrollController(isHostAlive = { hostAliveState.value() })
    }
    DisposableEffect(controller, listState, view) {
        controller.attach(
            listState = listState,
            scope = scope,
            preDrawHost = view,
            itemCountProvider = { itemCountState.value() },
        )
        onDispose {
            controller.detach()
        }
    }
    return controller
}
