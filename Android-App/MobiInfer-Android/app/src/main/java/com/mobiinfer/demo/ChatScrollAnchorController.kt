package com.mobiinfer.demo

import androidx.recyclerview.widget.RecyclerView

/**
 * Pure scroll/follow policies shared by the Compose chat list controller and
 * the unit tests that used to cover the legacy RecyclerView anchor.
 */
internal object ChatScrollAnchorController {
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

    internal fun computeLastItemSpan(decoratedHeight: Int, viewHeight: Int, totalMargins: Int): Int {
        val baseHeight = if (decoratedHeight > 0) decoratedHeight else viewHeight
        return baseHeight + totalMargins
    }
}
