package com.mobiinfer.demo

import java.lang.reflect.InvocationTargetException
import org.junit.Assert.assertEquals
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
        // As in CrossConversationCallbackRaceTest, skip Android construction only.
        // All methods invoked below are the real compiled Activity methods.
        activity = allocateWithoutConstructor()
        drawer = allocateWithoutConstructor()
        // The drawer may render (and read string resources) while confirming.
        ConversationDrawerAndPersistenceController::class.java.getDeclaredField("activity")
            .apply { isAccessible = true }.set(drawer, activity)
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

        assertEquals("A", callConversationId)
        assertApplicationContextBoundary { publishTurn() }
        assertApplicationContextBoundary { publishRecap() }
    }

    private var callConversationId: String?
        get() = getField("omniConversationId") as String?
        set(value) = setField("omniConversationId", value)

    private fun confirmDeletion(ids: Set<String>) {
        // Execute the dialog's actual confirmation callback, including its detach
        // hook, up to the first Android framework call (drawer rendering or the
        // application-context read). This is before lifecycleScope can enqueue
        // deletion: detachment must already be synchronous here.
        // Kotlin orders the captured (activity, ids) by first use; match either order.
        val confirmation = MainActivity::class.java.declaredMethods.single {
            it.name.startsWith("confirmDeleteConversations\$lambda\$") &&
                it.parameterTypes.toSet() == setOf(MainActivity::class.java, Set::class.java)
        }.apply { isAccessible = true }
        val args = confirmation.parameterTypes.map { if (it == Set::class.java) ids else activity }
        assertAndroidBoundary { confirmation.invoke(null, *args.toTypedArray()) }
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

    private fun assertAndroidBoundary(action: () -> Unit) {
        try {
            action()
            fail("Expected an unmocked Android framework boundary")
        } catch (e: InvocationTargetException) {
            val cause = e.targetException
            assertEquals(RuntimeException::class.java, cause.javaClass)
            assertTrue(cause.stackTrace.first().className.startsWith("android."))
            assertTrue(cause.message.orEmpty().contains("not mocked"))
        }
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
            val cause = e.targetException
            assertEquals(RuntimeException::class.java, cause.javaClass)
            assertEquals("android.content.ContextWrapper", cause.stackTrace.first().className)
            assertEquals("getApplicationContext", cause.stackTrace.first().methodName)
            assertTrue(cause.message.orEmpty().contains("not mocked"))
        }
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
