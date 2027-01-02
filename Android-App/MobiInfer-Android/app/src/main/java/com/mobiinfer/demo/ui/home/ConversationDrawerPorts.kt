package com.mobiinfer.demo.ui.home

/** State emitted by the conversation drawer controller to its UI host. */
data class ConversationDrawerContentState(
    val conversations: List<HomeDrawerConversationItem> = emptyList(),
    val selection: HomeDrawerSelectionState = HomeDrawerSelectionState(),
)

/**
 * UI port for the conversation drawer list and batch-selection controls.
 * Business/persistence rules stay in ConversationDrawerAndPersistenceController;
 * HomeDrawer receives this state through the Compose bridge below.
 */
interface ConversationDrawerUiPort {
    fun render(state: ConversationDrawerContentState)
    fun closeDrawer()
}

/** Callback bridge used by the Compose page's HomeDrawer. */
class ComposeConversationDrawerUiPort(
    private val onRender: (ConversationDrawerContentState) -> Unit,
    private val onCloseDrawer: () -> Unit,
) : ConversationDrawerUiPort {
    override fun render(state: ConversationDrawerContentState) = onRender(state)
    override fun closeDrawer() = onCloseDrawer()
}
