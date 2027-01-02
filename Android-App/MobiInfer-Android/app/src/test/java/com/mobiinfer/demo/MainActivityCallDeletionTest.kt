package com.mobiinfer.demo

import java.lang.reflect.InvocationTargetException
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Before
import org.junit.Test
import sun.misc.Unsafe

class MainActivityCallDeletionTest {
    private lateinit var activity: MainActivity
    private lateinit var drawer: ConversationDrawerAndPersistenceController
    private val recap = DuplexCallRecapFormatter().buildSession(DuplexCallMode.VOICE, 10_000, 123)

    @Before fun setUp() {
        // As in CrossConversationCallbackRaceTest, skip Android Activity construction only.
        // ConversationDrawerAndPersistenceController uses its real constructor and all
        // methods invoked below are the real compiled Activity methods.
        activity = allocateWithoutConstructor()
        drawer = ConversationDrawerAndPersistenceController(
            activity = activity,
            messages = mutableListOf(),
            currentConversationId = { getField("currentConversationId") as String? },
            currentConversationLoadToken = { 0L },
            isLoadingConversation = { false },
            advanceMessageIdCounter = {},
            onOpenConversation = {},
            onConfirmDeleteConversations = {},
            onExportConversations = {},
        )
        setField("conversationDrawerController\$delegate", lazyOf(drawer))
        setField("currentConversationId", "B")
        setField("trackedCallRecaps", linkedMapOf<Long, Any>())
        callConversationId = "A"
    }

    @Test fun confirmedDeletionDropsLateTurnBeforeItCanReachPersistence() {
        confirmDeletion(setOf("A"))

        publishTurn()

        assertNull(callConversationId)
        assertEquals("B", getField("currentConversationId"))
    }

    @Test fun confirmedBulkDeletionDropsLateRecapBeforeItCanReachPersistence() {
        confirmDeletion(setOf("A", "C"))

        publishRecap()

        assertNull(callConversationId)
        assertEquals("B", getField("currentConversationId"))
    }

    @Test fun deletingAnotherConversationStillRoutesBothCallbacksToPersistence() {
        confirmDeletion(setOf("C"))

        assertEquals("A", callConversationId)
        assertApplicationContextBoundary { publishTurn() }
        assertApplicationContextBoundary { publishRecap() }
    }

    @Test fun anUnsavedCallTargetStillRoutesItsFirstResultAfterSwitchingAway() {
        callConversationId = "draft"

        assertApplicationContextBoundary { publishTurn() }
        assertApplicationContextBoundary { publishRecap() }
        assertEquals("draft", callConversationId)
    }

    @Test fun aNewCallCanRouteResultsAfterThePreviousTargetWasDeleted() {
        confirmDeletion(setOf("A"))
        callConversationId = "C"

        assertApplicationContextBoundary { publishTurn() }
        assertApplicationContextBoundary { publishRecap() }
        assertEquals("C", callConversationId)
    }

    @Test fun confirmationStopsFurtherCallbacksAfterAnEarlierTurnWasRouted() {
        assertApplicationContextBoundary { publishTurn() }

        confirmDeletion(setOf("A"))
        publishTurn()
        publishRecap()

        assertNull(callConversationId)
    }

    @Test fun deletingWithoutACallKeepsBothCallbacksDetached() {
        callConversationId = null

        confirmDeletion(setOf("C"))
        publishTurn()
        publishRecap()

        assertNull(callConversationId)
    }

    @Test fun anEmptyDeletionDoesNotDetachTheCallTarget() {
        MainActivity::class.java.getDeclaredMethod("confirmDeleteConversations", Set::class.java)
            .apply { isAccessible = true }.invoke(activity, emptySet<String>())
        activity.executeConfirmedDeleteConversations(emptySet())

        assertEquals("A", callConversationId)
        assertFalse(drawer.isDeletingConversations)
        assertApplicationContextBoundary { publishTurn() }
        assertApplicationContextBoundary { publishRecap() }
    }

    @Test fun confirmedDeletionClearsActiveDrawerSelectionAndDetachesCallTarget() {
        drawer.submitList(
            listOf(
                ConversationMeta(id = "A", title = "Call chat", createdAt = 1L, updatedAt = 1L),
                ConversationMeta(id = "B", title = "Current chat", createdAt = 2L, updatedAt = 2L),
            ),
            activeId = "B",
        )
        drawer.setSelecting(true)
        drawer.onConversationSelectionToggled("A")
        assertTrue(drawer.isSelecting)
        assertEquals(setOf("A"), drawer.checkedConversations())

        confirmDeletion(setOf("A"))

        assertFalse(drawer.isSelecting)
        assertTrue(drawer.checkedConversations().isEmpty())
        assertNull(callConversationId)
        publishTurn()
        publishRecap()
    }

    private var callConversationId: String?
        get() = getField("omniConversationId") as String?
        set(value) = setField("omniConversationId", value)

    private fun confirmDeletion(ids: Set<String>) {
        // Execute the dialog's actual confirmation handler, including its detach
        // hook and drawer selection cleanup, up to the first Android context read.
        // This is before lifecycleScope can enqueue deletion: detachment must
        // already be synchronous here.
        assertApplicationContextBoundary { activity.executeConfirmedDeleteConversations(ids) }
        assertTrue(drawer.isDeletingConversations)
    }

    private fun publishTurn() {
        MainActivity::class.java.getDeclaredMethod(
            "appendCallTurn", String::class.java, String::class.java, String::class.java,
        ).apply { isAccessible = true }.invoke(activity, "late speech", "late reply", null)
    }

    private fun publishRecap() {
        MainActivity::class.java.getDeclaredMethod(
            "appendCallRecap", String::class.java, MeetingMinutesExporter.Session::class.java,
            Long::class.javaPrimitiveType,
        ).apply { isAccessible = true }.invoke(activity, "late recap", recap, 1L)
    }

    private fun assertApplicationContextBoundary(action: () -> Unit) {
        // Use the standard mockable Android jar's fail-fast boundary. No Android
        // stub, filesystem replacement semantics, background writes, or Log calls
        // are needed. Detached callbacks must return without reaching this boundary;
        // the positive controls prove that attached callbacks do reach it.
        try {
            action()
            fail("Expected the Android application-context boundary")
        } catch (e: InvocationTargetException) {
            assertApplicationContextNotMocked(e.targetException)
        } catch (e: RuntimeException) {
            assertApplicationContextNotMocked(e)
        }
    }

    private fun assertApplicationContextNotMocked(cause: Throwable) {
        assertEquals(RuntimeException::class.java, cause.javaClass)
        assertEquals("android.content.ContextWrapper", cause.stackTrace.first().className)
        assertEquals("getApplicationContext", cause.stackTrace.first().methodName)
        assertTrue(cause.message.orEmpty().contains("not mocked"))
    }

    private fun setField(name: String, value: Any?) = MainActivity::class.java.getDeclaredField(name)
        .apply { isAccessible = true }.set(activity, value)

    private fun getField(name: String): Any? = MainActivity::class.java.getDeclaredField(name)
        .apply { isAccessible = true }.get(activity)

    private inline fun <reified T> allocateWithoutConstructor(): T = unsafe.allocateInstance(T::class.java) as T

    private companion object {
        val unsafe: Unsafe by lazy {
            Unsafe::class.java.getDeclaredField("theUnsafe").apply { isAccessible = true }.get(null) as Unsafe
        }
    }
}
