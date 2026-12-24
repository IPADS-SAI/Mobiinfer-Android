package com.mobiinfer.demo

/**
 * Pure scroll-offset math and bounded post-layout settle state machine for
 * keeping the chat `RecyclerView` anchored at the bottom across asynchronous
 * `ListAdapter.submitList` commits and multi-frame Markwon `TableRowsScheduler`
 * re-measures when streaming finishes.
 *
 * All timing and geometry inputs are passed explicitly so every transition is
 * deterministic and unit-testable on the JVM without Android views.
 */
internal class StreamingBottomAnchor(
    private val settleWindowMs: Long = DEFAULT_SETTLE_WINDOW_MS,
    private val maxPinsPerWindow: Int = DEFAULT_MAX_PINS_PER_WINDOW,
) {
    enum class LayoutAction {
        /** No scroll adjustment needed (disarmed or layout already settled). */
        NONE,
        /** Geometry changed or more content lies below the viewport: re-pin bottom. */
        PIN_BOTTOM,
        /** Settle window expired, user stopped following, or pin cap reached: detach listeners. */
        DISARM,
    }

    private var generation: Long = 0L
    private var armed: Boolean = false
    private var expiresAtMs: Long = 0L
    private var pinsInWindow: Int = 0
    private var lastObservedItemCount: Int = -1
    private var lastObservedLastItemHeight: Int = -1
    private var lastObservedRecyclerHeight: Int = -1
    private var lastObservedPaddingTop: Int = -1
    private var lastObservedPaddingBottom: Int = -1

    val isArmed: Boolean
        get() = armed

    val currentToken: Long
        get() = generation

    /**
     * Reserves a generation token for an upcoming asynchronous `submitList`
     * commit callback. Any previously armed settle window is cancelled so a
     * stale commit or layout pass can never interfere with the newer commit.
     *
     * Returns [NO_TOKEN] (`0L`) when [shouldFollow] is `false`.
     */
    fun beginPendingCommit(shouldFollow: Boolean): Long {
        generation++
        disarmInternal()
        return if (shouldFollow) generation else NO_TOKEN
    }

    /**
     * Invoked when `ListAdapter.submitList`'s commit callback fires on the main
     * thread. Arms the bounded post-layout settle window only if [token] is
     * still current (no user drag, conversation switch, new generation, or
     * newer commit intervened) and [autoFollow] is still `true`.
     *
     * Returns `true` when the caller should pin to bottom and attach its layout
     * settle observer and timeout callback.
     */
    fun onCommit(token: Long, nowMs: Long, autoFollow: Boolean): Boolean {
        if (token == NO_TOKEN || token != generation || !autoFollow) {
            return false
        }
        armed = true
        expiresAtMs = nowMs + settleWindowMs
        pinsInWindow = 0
        resetObservedGeometry()
        return true
    }

    /**
     * Evaluates a RecyclerView layout pass while the settle window is active.
     *
     * Re-pins when the viewport still has content below (`canScrollDown`) or
     * when the last item / RecyclerView geometry changed (e.g., `TableRowSpan`
     * expanding asynchronously via `TableRowsScheduler`, or `tv_ai_metrics` /
     * input bar padding settling). Stops cleanly once geometry stabilizes and
     * the viewport is at the bottom, or when the window expires.
     */
    fun onLayoutChanged(
        nowMs: Long,
        autoFollow: Boolean,
        itemCount: Int,
        lastItemHeight: Int,
        recyclerHeight: Int,
        paddingTop: Int,
        paddingBottom: Int,
        canScrollDown: Boolean,
    ): LayoutAction {
        if (!armed) return LayoutAction.NONE
        if (!autoFollow || nowMs >= expiresAtMs || itemCount <= 0) {
            disarmInternal()
            return LayoutAction.DISARM
        }
        val geometryChanged = itemCount != lastObservedItemCount ||
            lastItemHeight != lastObservedLastItemHeight ||
            recyclerHeight != lastObservedRecyclerHeight ||
            paddingTop != lastObservedPaddingTop ||
            paddingBottom != lastObservedPaddingBottom
        lastObservedItemCount = itemCount
        lastObservedLastItemHeight = lastItemHeight
        lastObservedRecyclerHeight = recyclerHeight
        lastObservedPaddingTop = paddingTop
        lastObservedPaddingBottom = paddingBottom

        if (!canScrollDown && !geometryChanged) {
            return LayoutAction.NONE
        }
        if (pinsInWindow >= maxPinsPerWindow) {
            disarmInternal()
            return LayoutAction.DISARM
        }
        pinsInWindow++
        return LayoutAction.PIN_BOTTOM
    }

    /**
     * Invoked by the scheduled settle-window timeout runnable. Returns `true`
     * when [token] matches the active armed window and listeners should be
     * detached.
     */
    fun onTimeout(token: Long): Boolean {
        if (token == NO_TOKEN || token != generation || !armed) {
            return false
        }
        disarmInternal()
        return true
    }

    /**
     * Immediately disarms any active settle window and invalidates any
     * in-flight `submitList` commit callback (e.g., on user drag, new prompt,
     * conversation switch, or Activity destruction).
     */
    fun cancel() {
        generation++
        disarmInternal()
    }

    private fun disarmInternal() {
        armed = false
        expiresAtMs = 0L
        pinsInWindow = 0
        resetObservedGeometry()
    }

    private fun resetObservedGeometry() {
        lastObservedItemCount = -1
        lastObservedLastItemHeight = -1
        lastObservedRecyclerHeight = -1
        lastObservedPaddingTop = -1
        lastObservedPaddingBottom = -1
    }

    companion object {
        const val NO_TOKEN: Long = 0L
        const val DEFAULT_SETTLE_WINDOW_MS: Long = 600L
        const val DEFAULT_MAX_PINS_PER_WINDOW: Int = 16

        /**
         * Computes the `LinearLayoutManager.scrollToPositionWithOffset` offset
         * that aligns the bottom of the last item flush with the RecyclerView's
         * bottom content edge (`recyclerHeight - paddingBottom`).
         *
         * `LinearLayoutManager` places the item's top at `paddingTop + offset`:
         * - When `lastItemHeight > availableHeight`, `offset < 0` so the tail
         *   of a tall bubble sits flush with the bottom edge.
         * - When `lastItemHeight < availableHeight`, `offset > 0` so the bottom
         *   of a shorter bubble sits flush with the bottom edge while earlier
         *   messages fill the viewport above (and if total content is shorter
         *   than the viewport, `LinearLayoutManager.fixLayoutStartGap` clamps
         *   item 0 cleanly to `paddingTop` with no top gap).
         *
         * Positive offsets must NOT be clamped to `0`: clamping to `0` snaps
         * any item shorter than the viewport (including a Markdown table during
         * its 1-frame `TableRowSpan` re-measure) up to the top of the screen.
         *
         * Returns `null` when either the viewport or the last item has not been
         * measured yet (`<= 0`), signaling callers to fall back to
         * `scrollToPosition(lastIndex)`.
         */
        fun computeBottomAnchorOffset(
            recyclerHeight: Int,
            paddingTop: Int,
            paddingBottom: Int,
            lastItemHeight: Int,
        ): Int? {
            val availableHeight = recyclerHeight - paddingTop - paddingBottom
            if (availableHeight <= 0 || lastItemHeight <= 0) return null
            return availableHeight - lastItemHeight
        }
    }
}
