package com.mobiinfer.demo.ui.home

import com.mobiinfer.demo.ChatMessage

/**
 * UI port used by coordinators to update the chat list without depending on
 * RecyclerView. [HomeChatListState] implements this contract for Compose.
 */
internal interface ChatListUiPort {
    val currentList: List<ChatMessage>
    val itemCount: Int

    fun submitList(list: List<ChatMessage>, commit: (() -> Unit)? = null)
    fun notifyItemChanged(position: Int)

    fun setActiveAiMessage(id: Long)
    fun clearActiveAiMessage()
    fun updateStreamingText(id: Long, text: String)
    fun showPendingReply(id: Long, waiting: Boolean)
    fun updatePrefillStatus(id: Long, status: String?)

    fun setActiveDownload(id: Long)
    fun clearActiveDownload()
    fun updateDownloadProgress(id: Long, fraction: Float, status: String?)

    fun updateImageItem(item: ChatMessage.ImageResult, allMessages: List<ChatMessage>? = null)
    fun refreshImageReseedActions()
}
