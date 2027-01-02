package com.mobiinfer.demo.ui.home

import com.mobiinfer.demo.ChatMessage

/** Scroll/follow contract used by chat coordinators, independent of the host list. */
internal interface ChatScrollUiPort {
    fun followStreamingIfAtBottom()
    fun scrollToBottom()
    fun resetForNewOutgoingTurn()
    fun cancel()
    fun submitCompletedStreamList(snapshot: List<ChatMessage>)
}

internal class ComposeChatScrollPort(
    private val controller: HomeChatScrollController,
    private val listState: HomeChatListState,
) : ChatScrollUiPort {
    override fun followStreamingIfAtBottom() = controller.followStreamingIfAtBottom()
    override fun scrollToBottom() = controller.scrollToBottom()
    override fun resetForNewOutgoingTurn() = controller.resetForNewOutgoingTurn()
    override fun cancel() = controller.cancel()
    override fun submitCompletedStreamList(snapshot: List<ChatMessage>) {
        controller.submitCompletedStreamList(controller.autoFollowStreaming) {
            listState.submitList(snapshot)
        }
    }
}
