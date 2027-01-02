package com.mobiinfer.demo

import androidx.compose.ui.text.TextRange
import androidx.compose.ui.text.input.TextFieldValue
import com.mobiinfer.demo.ui.home.HomeDocumentAttachmentUiState
import com.mobiinfer.demo.ui.home.HomeHoldToTalkHudUiState
import com.mobiinfer.demo.ui.home.HomeImageAttachmentUiState
import com.mobiinfer.demo.ui.home.HomeUiStateHolder
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class HomeUiStateHolderTest {
    @Test
    fun inputControllerUpdatesComposerStateAndNotifiesListener() {
        val holder = HomeUiStateHolder(versionLabel = "v-test")
        var notifications = 0
        holder.onInputTextChanged = { notifications++ }

        holder.setInputText("hello")
        assertEquals("hello", holder.inputController.getText())
        assertEquals("hello", holder.inputBar.input.value.text)
        assertEquals(1, notifications)

        holder.updateInputValue(TextFieldValue("hello world", TextRange(0, 5)))
        holder.inputController.replaceSelection("MobiInfer")
        assertEquals("MobiInfer world", holder.inputController.getText())
        assertEquals(TextRange(9), holder.inputBar.input.value.selection)

        holder.inputController.moveCursorToEnd()
        assertEquals(TextRange(15), holder.inputBar.input.value.selection)

        holder.inputController.clearText()
        assertEquals("", holder.inputController.getText())
        assertTrue(notifications >= 4)
    }

    @Test
    fun documentPortProjectsExtractingReadyAndHiddenStates() {
        val holder = HomeUiStateHolder(versionLabel = "v-test")
        var expanded = false

        holder.documentUiPort.showExtracting("notes.txt", "Extracting")
        assertEquals(
            HomeDocumentAttachmentUiState.Extracting("notes.txt"),
            holder.inputBar.document,
        )

        holder.documentUiPort.showReady(
            name = "notes.txt",
            meta = "TXT · 12 B",
            expandLabel = "Expand context",
            onExpand = { expanded = true },
        )
        val ready = holder.inputBar.document as HomeDocumentAttachmentUiState.Ready
        assertEquals("notes.txt", ready.fileName)
        assertEquals("TXT · 12 B", ready.meta)
        assertEquals("Expand context", ready.expandContextLabel)
        holder.documentExpandAction?.invoke()
        assertTrue(expanded)

        holder.documentUiPort.hide()
        assertEquals(HomeDocumentAttachmentUiState.Hidden, holder.inputBar.document)
        assertNull(holder.documentExpandAction)
    }

    @Test
    fun imagePortTracksVisibilityLoadingReadyAndThumbnailClear() {
        val holder = HomeUiStateHolder(versionLabel = "v-test")
        assertFalse(holder.imageUiPort.isShowing())

        holder.imageUiPort.showLoading("Loading")
        assertTrue(holder.imageUiPort.isShowing())
        assertEquals(HomeImageAttachmentUiState.Loading, holder.inputBar.image)

        holder.imageUiPort.showReady("photo.png", "1080 × 2400", null)
        val ready = holder.inputBar.image as HomeImageAttachmentUiState.Ready
        assertEquals("photo.png", ready.fileName)
        assertEquals("1080 × 2400", ready.meta)
        assertNull(ready.thumbnail)

        holder.imageUiPort.clearThumbnail()
        assertTrue(holder.imageUiPort.isShowing())
        holder.imageUiPort.hide()
        assertFalse(holder.imageUiPort.isShowing())
        assertEquals(HomeImageAttachmentUiState.Hidden, holder.inputBar.image)
    }

    @Test
    fun screenStateProjectsTopBarDrawerAndLoadingValues() {
        val holder = HomeUiStateHolder(versionLabel = "v-1.2.3")
        holder.drawerVisible = true
        holder.drawerCompactContext = com.mobiinfer.demo.ui.home.HomeDrawerCompactContextState(canCompactNow = true)
        holder.loading = com.mobiinfer.demo.ui.home.HomeScreenLoadingState(visible = true, message = "Loading")

        assertEquals(R.string.app_title, holder.topChromeState().topBar.titleRes)
        assertEquals("v-1.2.3", holder.drawerState().versionLabel)
        assertTrue(holder.drawerState().compactContext.canCompactNow)
        assertTrue(holder.loading.visible)
        assertEquals("Loading", holder.loading.message)
        assertTrue(holder.drawerVisible)
    }

    @Test
    fun holdToTalkHudStateProjectsThroughInputBar() {
        val holder = HomeUiStateHolder(versionLabel = "v-test")
        assertFalse(holder.inputBar.holdToTalkHud.visible)
        holder.updateInput { st ->
            st.copy(
                holdToTalkHud = HomeHoldToTalkHudUiState(
                    visible = true,
                    cancelling = true,
                    startedAtElapsedRealtime = 1234L,
                )
            )
        }
        val hud = holder.inputBar.holdToTalkHud
        assertTrue(hud.visible)
        assertTrue(hud.cancelling)
        assertEquals(1234L, hud.startedAtElapsedRealtime)
        holder.holdToTalkLevel.floatValue = 0.5f
        assertEquals(0.5f, holder.holdToTalkLevel.floatValue, 0f)
        assertTrue(holder.inputBar.holdToTalkHud.visible)
        holder.updateInput { st -> st.copy(holdToTalkHud = HomeHoldToTalkHudUiState()) }
        assertFalse(holder.inputBar.holdToTalkHud.visible)
    }

    @Test
    fun replaceSelectionHandlesReversedSelection() {
        val holder = HomeUiStateHolder(versionLabel = "v-test")
        holder.updateInputValue(TextFieldValue("hello world", TextRange(11, 6)))
        holder.inputController.replaceSelection("compose")
        assertEquals("hello compose", holder.inputText())
        assertEquals(TextRange(13), holder.inputBar.input.value.selection)
    }
}
