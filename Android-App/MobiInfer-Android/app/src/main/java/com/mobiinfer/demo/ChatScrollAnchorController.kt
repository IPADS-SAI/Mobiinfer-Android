package com.mobiinfer.demo

import android.os.SystemClock
import android.view.MotionEvent
import android.view.View
import android.view.ViewGroup
import androidx.core.view.OneShotPreDrawListener
import androidx.core.view.doOnPreDraw
import androidx.recyclerview.widget.LinearLayoutManager
import androidx.recyclerview.widget.RecyclerView

/**
 * Coordinates chat list auto-follow during streaming and post-stream
 * bottom-settle pinning for [MainActivity].
 *
 * Isolates the RecyclerView scroll listener, layout-change observer, and
 * [StreamingBottomAnchor] lifecycle from [MainActivity].
 */
internal class ChatScrollAnchorController(
    private val recyclerViewProvider: () -> RecyclerView?,
    private val chatAdapterProvider: () -> ChatAdapter,
    private val isHostAlive: () -> Boolean,
) {
    /**
     * Pure state machine governing whether live streaming tokens should
     * auto-follow the bottom of the chat list.
     *
     * Rules:
     * - Touch-down immediately suspends pinning so auto-scroll never fights
     *   a finger before touch slop enters [RecyclerView.SCROLL_STATE_DRAGGING].
     * - Any drag or upward scroll (`dy < 0`) disengages auto-follow and keeps
     *   it disengaged across idle layout passes (`onScrolled` while `IDLE`).
     * - Auto-follow only re-engages when the user actively scrolls downward
     *   (`dy > 0`) back to the bottom, settles at the bottom after a non-upward
     *   gesture, or starts a new outgoing turn.
     */
    internal class AutoFollowStateMachine {
        var autoFollow: Boolean = true
            private set
        var isTouchDown: Boolean = false
            private set
        private var draggedUpward: Boolean = false

        fun canAutoPin(scrollState: Int): Boolean =
            autoFollow && !isTouchDown && scrollState == RecyclerView.SCROLL_STATE_IDLE

        fun onTouchDown() {
            isTouchDown = true
        }

        fun onTouchUpOrCancel() {
            isTouchDown = false
        }

        fun onScrollStateChanged(newState: Int, atBottom: Boolean) {
            when (newState) {
                RecyclerView.SCROLL_STATE_DRAGGING -> {
                    autoFollow = false
                    draggedUpward = false
                }
                RecyclerView.SCROLL_STATE_IDLE -> {
                    if (!draggedUpward && atBottom) {
                        autoFollow = true
                    }
                    draggedUpward = false
                }
            }
        }

        fun onScrolled(scrollState: Int, dy: Int, atBottom: Boolean) {
            // Never re-enable auto-follow during IDLE layout passes: growing
            // streaming bubbles emit synthetic onScrolled(0, 0) events.
            if (scrollState == RecyclerView.SCROLL_STATE_IDLE) return
            when {
                dy < 0 -> {
                    draggedUpward = true
                    autoFollow = false
                }
                dy > 0 -> {
                    draggedUpward = false
                    if (atBottom) autoFollow = true
                }
            }
        }

        fun resetForNewOutgoingTurn() {
            isTouchDown = false
            draggedUpward = false
            autoFollow = true
        }
    }

    private val followState = AutoFollowStateMachine()

    val autoFollowStreaming: Boolean
        get() = followState.autoFollow

    private var streamingScroll: OneShotPreDrawListener? = null
    private val bottomSettleAnchor = StreamingBottomAnchor()
    private var bottomSettleListenerAttached = false
    private var bottomSettlePinPosted = false
    private var bottomSettleTimeoutRunnable: Runnable? = null

    private val bottomSettlePinRunnable = Runnable {
        bottomSettlePinPosted = false
        if (bottomSettleAnchor.isArmed) {
            pinChatToBottomNow(onlyIfFollowing = true)
        }
    }

    private val bottomSettleLayoutListener = View.OnLayoutChangeListener { _, _, _, _, _, _, _, _, _ ->
        val recyclerChat = recyclerViewProvider() ?: return@OnLayoutChangeListener
        if (!bottomSettleAnchor.isArmed) {
            detachBottomSettleObservers()
            return@OnLayoutChangeListener
        }
        val adapterCount = chatAdapterProvider().itemCount
        val layoutManager = recyclerChat.layoutManager as? LinearLayoutManager
        val lastItemHeight = if (layoutManager != null && adapterCount > 0) {
            layoutManager.findViewByPosition(adapterCount - 1)
                ?.let { measureLastItemSpan(layoutManager, it) } ?: 0
        } else {
            0
        }
        val action = bottomSettleAnchor.onLayoutChanged(
            nowMs = SystemClock.uptimeMillis(),
            autoFollow = autoFollowStreaming && !followState.isTouchDown,
            itemCount = adapterCount,
            lastItemHeight = lastItemHeight,
            recyclerHeight = recyclerChat.height,
            paddingTop = recyclerChat.paddingTop,
            paddingBottom = recyclerChat.paddingBottom,
            canScrollDown = recyclerChat.canScrollVertically(1),
        )
        when (action) {
            StreamingBottomAnchor.LayoutAction.PIN_BOTTOM -> {
                if (!bottomSettlePinPosted) {
                    bottomSettlePinPosted = true
                    recyclerChat.post(bottomSettlePinRunnable)
                }
            }
            StreamingBottomAnchor.LayoutAction.DISARM -> detachBottomSettleObservers()
            StreamingBottomAnchor.LayoutAction.NONE -> Unit
        }
    }

    fun attachScrollListener(recyclerChat: RecyclerView) {
        recyclerChat.addOnItemTouchListener(object : RecyclerView.SimpleOnItemTouchListener() {
            override fun onInterceptTouchEvent(rv: RecyclerView, e: MotionEvent): Boolean {
                when (e.actionMasked) {
                    MotionEvent.ACTION_DOWN -> {
                        followState.onTouchDown()
                        // Cancel any pending pre-draw pin immediately so streaming
                        // tokens never yank the list under the user's finger.
                        cancel()
                    }
                    MotionEvent.ACTION_UP,
                    MotionEvent.ACTION_CANCEL -> {
                        followState.onTouchUpOrCancel()
                    }
                }
                return false
            }

            override fun onRequestDisallowInterceptTouchEvent(disallowIntercept: Boolean) {
                if (disallowIntercept) {
                    // If a child view (e.g., text-selection handle) takes over the
                    // gesture, RecyclerView will not receive ACTION_UP/CANCEL in
                    // onInterceptTouchEvent; release the touch hold so auto-follow
                    // cannot remain permanently stuck.
                    followState.onTouchUpOrCancel()
                }
            }
        })
        recyclerChat.addOnScrollListener(object : RecyclerView.OnScrollListener() {
            override fun onScrollStateChanged(view: RecyclerView, newState: Int) {
                if (newState == RecyclerView.SCROLL_STATE_DRAGGING ||
                    newState == RecyclerView.SCROLL_STATE_SETTLING
                ) {
                    // User initiated a drag or fling: immediately cancel any
                    // post-stream settle anchor so we never fight their touch.
                    cancel()
                }
                followState.onScrollStateChanged(newState, isChatAtBottom())
            }

            override fun onScrolled(view: RecyclerView, dx: Int, dy: Int) {
                followState.onScrolled(view.scrollState, dy, isChatAtBottom())
            }
        })
    }

    fun resetForNewOutgoingTurn() {
        cancel()
        followState.resetForNewOutgoingTurn()
    }

    fun isChatAtBottom(): Boolean {
        val recyclerChat = recyclerViewProvider() ?: return true
        return !recyclerChat.canScrollVertically(1)
    }

    /**
     * Auto-scroll used by the streaming path: keeps the newest tokens visible
     * only while the user is following along at the bottom and not touching.
     */
    fun followStreamingIfAtBottom() {
        if (!isHostAlive()) return
        val recyclerChat = recyclerViewProvider() ?: return
        if (!followState.canAutoPin(recyclerChat.scrollState) || streamingScroll != null) return
        streamingScroll = recyclerChat.doOnPreDraw {
            streamingScroll = null
            pinChatToBottomNow(onlyIfFollowing = true)
        }
    }

    fun pinChatToBottomNow(onlyIfFollowing: Boolean) {
        if (!isHostAlive()) return
        val recyclerChat = recyclerViewProvider() ?: return
        if (onlyIfFollowing && !followState.canAutoPin(recyclerChat.scrollState)) return
        val adapterCount = chatAdapterProvider().itemCount
        if (adapterCount == 0) return
        val layoutManager = recyclerChat.layoutManager as? LinearLayoutManager ?: return
        val lastPos = adapterCount - 1
        val lastView = layoutManager.findViewByPosition(lastPos)
        if (lastView != null) {
            val margin = (lastView.layoutParams as? ViewGroup.MarginLayoutParams)?.bottomMargin ?: 0
            val bottom = layoutManager.getDecoratedBottom(lastView) + margin
            val viewportBottom = recyclerChat.height - recyclerChat.paddingBottom
            if (bottom > viewportBottom) recyclerChat.scrollBy(0, bottom - viewportBottom)
        } else {
            recyclerChat.scrollToPosition(lastPos)
        }
    }

    fun scrollToBottom() {
        if (!isHostAlive()) return
        recyclerViewProvider()?.post {
            pinChatToBottomNow(onlyIfFollowing = false)
        }
    }

    fun cancel() {
        streamingScroll?.removeListener()
        streamingScroll = null
        bottomSettleAnchor.cancel()
        detachBottomSettleObservers()
    }

    /**
     * Commits a stream-completion snapshot to [ChatAdapter] and, when the user
     * was following along at the bottom, pins the viewport after `DiffUtil`
     * commits and keeps a bounded settle observer armed while Markwon's
     * `TableRowsScheduler` finishes measuring any final `TableRowSpan` rows.
     */
    fun submitCompletedStreamList(
        snapshot: List<ChatMessage>,
        shouldFollowBottom: Boolean = autoFollowStreaming,
    ) {
        if (!isHostAlive()) {
            chatAdapterProvider().submitList(snapshot)
            return
        }
        val token = bottomSettleAnchor.beginPendingCommit(shouldFollowBottom)
        detachBottomSettleObservers()
        chatAdapterProvider().submitList(snapshot) {
            if (!isHostAlive()) return@submitList
            if (bottomSettleAnchor.onCommit(token, SystemClock.uptimeMillis(), autoFollowStreaming)) {
                attachBottomSettleObservers(token)
                followStreamingIfAtBottom()
            }
        }
    }

    private fun attachBottomSettleObservers(token: Long) {
        val recyclerChat = recyclerViewProvider() ?: return
        if (!bottomSettleListenerAttached) {
            recyclerChat.addOnLayoutChangeListener(bottomSettleLayoutListener)
            bottomSettleListenerAttached = true
        }
        bottomSettleTimeoutRunnable?.let { recyclerChat.removeCallbacks(it) }
        val timeout = Runnable {
            if (bottomSettleAnchor.onTimeout(token)) {
                detachBottomSettleObservers()
            }
        }
        bottomSettleTimeoutRunnable = timeout
        recyclerChat.postDelayed(timeout, StreamingBottomAnchor.DEFAULT_SETTLE_WINDOW_MS)
    }

    private fun detachBottomSettleObservers() {
        val recyclerChat = recyclerViewProvider()
        if (recyclerChat != null) {
            if (bottomSettleListenerAttached) {
                recyclerChat.removeOnLayoutChangeListener(bottomSettleLayoutListener)
                bottomSettleListenerAttached = false
            }
            bottomSettleTimeoutRunnable?.let { recyclerChat.removeCallbacks(it) }
            if (bottomSettlePinPosted) {
                recyclerChat.removeCallbacks(bottomSettlePinRunnable)
                bottomSettlePinPosted = false
            }
        } else {
            bottomSettleListenerAttached = false
            bottomSettlePinPosted = false
        }
        bottomSettleTimeoutRunnable = null
    }

    companion object {
        internal fun measureLastItemSpan(layoutManager: LinearLayoutManager, view: View): Int {
            val lp = view.layoutParams as? ViewGroup.MarginLayoutParams
            val margins = if (lp != null) lp.topMargin + lp.bottomMargin else 0
            val decorated = layoutManager.getDecoratedBottom(view) - layoutManager.getDecoratedTop(view)
            return computeLastItemSpan(decorated, view.height, margins)
        }

        internal fun computeLastItemSpan(decoratedHeight: Int, viewHeight: Int, totalMargins: Int): Int {
            val baseHeight = if (decoratedHeight > 0) decoratedHeight else viewHeight
            return baseHeight + totalMargins
        }
    }
}
