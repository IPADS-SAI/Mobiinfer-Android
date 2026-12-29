package com.mobiinfer.demo

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.async
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.IOException

class ConversationReplayTest {
    @get:Rule val folder = TemporaryFolder()

    private val version = ConversationStore.FileVersion(1, 2, 300, 4, 5, 6, 7)
    private val history = listOf(
        ChatMessage.UserMessage(1, "same question"),
        ChatMessage.AiMessage(2, "previous answer"),
    )
    private val pending = ChatMessage.UserMessage(3, "same question")

    private suspend fun failureOf(block: suspend () -> Unit): Exception {
        try {
            block()
        } catch (e: Exception) {
            return e
        }
        throw AssertionError("Expected the operation to fail")
    }

    private class Chat(rows: List<ChatMessage>) {
        var id = "a"
        var token = 1L
        var saved: List<ChatMessage>? = rows
        val visible = mutableListOf<ChatMessage>(ChatMessage.WelcomeCard())
        var hidden = rows
        val bridge = ServerFirstChatBridge().apply { setSystemPrompt("system") }
        var candidate: ConversationStore.DisplayLoad? = null
        val replay = ConversationReplay({ id }, { token }, visible, { hidden }) { _, loaded ->
            candidate = loaded
            loaded?.rows ?: saved
        }
        var resets = 0

        fun prepare(textOnly: Boolean) {
            if (ChatPromptExecutionCoordinator.shouldResetContextBeforeFirstTurn(
                    isFirstUserTurn = replay.isFirstUserTurn(pendingRestore = false),
                    resetStatsForTextOnlyTurn = textOnly,
                    appliedSystemPrompt = bridge.getSystemPrompt(),
                    expectedSystemPrompt = "system",
                    hasCommittedTurns = bridge.hasCommittedTurns(),
                    pendingRestore = false,
                )
            ) {
                resets++
                bridge.reset(clearSystemPrompt = false)
            }
        }

        fun request(): List<*> {
            val (request, user) = bridge.buildTurnRequest("test", "same question", 32, false, 0f)
            val body = LocalServerChatClient.serializeChatRequest(request)
            bridge.commitTurn(user, "new answer")
            return (LocalServerChatClient.MinimalJson.parse(body) as Map<*, *>)["messages"] as List<*>
        }
    }

    @Test
    fun completeUnchangedRowsCanBeReusedOnceAcrossAModelSwitch() = runBlocking {
        val chat = Chat(history)
        val loaded = ConversationStore.DisplayLoad(history.toMutableList(), version)
        chat.replay.rememberLoaded(loaded)
        chat.replay.clear(keepLoaded = true)
        val target = checkNotNull(chat.replay.capture())
        chat.visible += pending
        chat.visible += ChatMessage.AiMessage(4, "", isLoadingPlaceholder = true)
        repeat(2) { attempt ->
            chat.replay.restore(target, pending.id) { turns ->
                assertEquals(listOf("same question", "previous answer"), turns.map { it.text })
            }
            if (attempt == 0) assertSame(loaded, chat.candidate) else assertNull(chat.candidate)
        }
    }

    @Test
    fun aDifferentOwnerOrChangedRowsForceTheSerialRead() = runBlocking {
        val changes = listOf<Chat.() -> Unit>(
            { id = "b" },
            { token++ },
            { replay.clear() },
            { hidden = hidden.dropLast(1) },
            { hidden = listOf(ChatMessage.UserMessage(1, "edited"), history.last()) },
            { hidden = hidden.reversed() },
            { visible += ChatMessage.ImageResult(5, "late", null, null, requestedByModel = true) },
        )
        for (change in changes) {
            val chat = Chat(history)
            chat.replay.rememberLoaded(ConversationStore.DisplayLoad(history.toMutableList(), version))
            chat.change()
            chat.saved = listOf(ChatMessage.UserMessage(9, "new checkpoint"), history.last())
            val target = checkNotNull(chat.replay.capture())
            chat.visible += pending
            chat.replay.restore(target, pending.id) { turns -> assertEquals("new checkpoint", turns.first().text) }
            assertNull(chat.candidate)
        }
    }

    @Test
    fun changedFileOrGeneratedImageInvalidatesDisplayRows() {
        val png = folder.newFile("result.png")
        val photo = ChatMessage.UserMessage(1, "photo", imageUri = "content://photo")
        val image = ChatMessage.ImageResult(2, "draw", png.absolutePath, null, requestedByModel = true)
        val file = folder.newFile("messages.json")
        file.writeText(ConversationStore.messagesJson(listOf(photo, image)).toString())
        var previews = 0
        val rows = checkNotNull(ConversationStore.readMessages(file) { previews++; null })
        val loaded = ConversationStore.DisplayLoad(rows, version)
        assertSame(rows, loaded.reusableRows(version))
        assertNull(loaded.reusableRows(null))
        assertNull(loaded.reusableRows(version.copy(inode = 7)))
        assertNull(loaded.reusableRows(version.copy(changedNanos = 8)))
        assertNull(ConversationStore.DisplayLoad(rows, null).reusableRows(null))
        assertEquals(rows, ConversationStore.readMessages(file))
        assertEquals(1, previews)
        assertTrue(png.delete())
        assertNull(loaded.reusableRows(version))
        var missing = false
        assertEquals(listOf(photo), ConversationStore.readMessages(file, onMissingImage = { missing = true }))
        assertTrue(missing)
    }

    @Test
    fun hiddenHistorySurvivesTextAndImagePreparationWithoutDuplicatingPendingPrompt() = runBlocking {
        for (image in listOf(false, true)) {
            val chat = Chat(history)
            val target = checkNotNull(chat.replay.capture())
            chat.visible += pending.copy(excludeFromHistory = image)
            chat.saved = history + pending
            assertTrue(chat.replay.isFirstUserTurn(false))
            chat.replay.restore(target, pending.id) { turns ->
                assertEquals(listOf("same question", "previous answer"), turns.map { it.text })
                chat.bridge.restoreTurns(turns.map { it to emptyList() })
            }
            assertFalse(chat.replay.isFirstUserTurn(false))
            assertTrue(chat.replay.isFirstUserTurn(true))
            if (image) {
                chat.prepare(textOnly = true)
                chat.bridge.addPendingImage(byteArrayOf(1, 2, 3))
                chat.visible[chat.visible.lastIndex] = pending
            }
            chat.prepare(textOnly = !image)
            val sent = chat.request().map { it as Map<*, *> }
            assertEquals(0, chat.resets)
            assertEquals(listOf("system", "user", "assistant", "user"), sent.map { it["role"] })
            assertEquals("same question", sent[1]["content"])
            assertEquals("previous answer", sent[2]["content"])
            assertTrue(sent.last()["content"].toString().contains("same question"))
            assertEquals(image, sent.last()["content"].toString().contains("image_url"))
            assertFalse(chat.bridge.hasPendingImages())
            chat.replay.clear()
            assertTrue(chat.replay.isFirstUserTurn(false))
        }
    }

    @Test
    fun newDraftDisplayRowsAndExcludedTurnsDoNotAuthorizeStaleHistoryOrMedia() = runBlocking {
        val excluded = listOf(
            ChatMessage.UserMessage(1, "cancelled", excludeFromHistory = true),
            ChatMessage.AiMessage(2, "partial"),
        )
        for (rows in listOf(emptyList(), listOf(ChatMessage.WelcomeCard()), excluded)) {
            val chat = Chat(rows)
            if (rows.isEmpty()) chat.saved = null
            val target = checkNotNull(chat.replay.capture())
            chat.visible += pending
            chat.bridge.restoreTurns(listOf(ChatHistoryTurn("user", "stale") to emptyList()))
            chat.bridge.addPendingImage(byteArrayOf(1, 2, 3))
            chat.replay.restore(target) { assertTrue(it.isEmpty()) }
            chat.prepare(textOnly = true)
            assertEquals(1, chat.resets)
            assertFalse(chat.bridge.hasPendingImages())
            assertEquals(2, chat.request().size)
        }
    }

    @Test
    fun failedReadCancelledOrRejectedReplayBlocksSubmissionAndCanRetry() = runBlocking {
        val chat = Chat(history)
        val target = checkNotNull(chat.replay.capture())
        chat.visible += pending
        var sends = 0
        suspend fun send(failure: Exception?) {
            chat.replay.restore(target, pending.id) { turns ->
                if (failure != null) throw failure
                chat.bridge.restoreTurns(turns.map { it to emptyList() })
            }
            chat.prepare(textOnly = true)
            assertEquals(4, chat.request().size)
            sends++
        }
        chat.saved = null
        assertTrue(failureOf { send(null) } is IOException)
        chat.saved = history + pending
        for (error in listOf(IllegalStateException("not ready"), CancellationException("cancelled"))) {
            val failure = failureOf { send(error) }
            assertEquals(error.javaClass, failure.javaClass)
            assertEquals(error.message, failure.message)
            assertTrue(chat.replay.isFirstUserTurn(false))
            assertEquals(0, sends)
        }
        send(null)
        assertEquals(1, sends)
    }

    @Test
    fun aLateReplayCannotAuthorizeADifferentChatOrAReopenedCopyOfTheSameChat() = runBlocking {
        for (reopen in listOf(false, true)) {
            val chat = Chat(history)
            val target = checkNotNull(chat.replay.capture())
            chat.visible += pending
            val started = CompletableDeferred<Unit>()
            val resume = CompletableDeferred<Unit>()
            val delayed = async {
                chat.replay.restore(target) { turns ->
                    started.complete(Unit)
                    resume.await()
                    chat.bridge.restoreTurns(turns.map { it to emptyList() })
                }
            }
            withTimeout(5_000) { started.await() }
            if (reopen) chat.token++ else chat.id = "b"
            resume.complete(Unit)
            assertTrue(failureOf { delayed.await() } is CancellationException)
            chat.prepare(textOnly = true)
            assertEquals(1, chat.resets)
            assertEquals(2, chat.request().size)
        }
    }
}
