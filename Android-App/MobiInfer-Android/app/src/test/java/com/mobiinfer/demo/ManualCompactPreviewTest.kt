package com.mobiinfer.demo

import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference

class ManualCompactPreviewTest {

    private lateinit var scope: CoroutineScope

    @Before
    fun setUp() {
        scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
    }

    @After
    fun tearDown() {
        scope.cancel()
    }

    @Test
    fun newerRequestWinsAndStaleComputationIsNeverDelivered() {
        val preview = ManualCompactPreview(scope, Dispatchers.Default)
        val firstStarted = CountDownLatch(1)
        val releaseFirst = CountDownLatch(1)
        val firstDelivered = CountDownLatch(1)
        val secondDelivered = CountDownLatch(1)
        val results = CopyOnWriteArrayList<String>()

        preview.request(
            compute = {
                firstStarted.countDown()
                releaseFirst.await(2, TimeUnit.SECONDS)
                true
            },
            onResult = {
                results += "first:$it"
                firstDelivered.countDown()
            },
        )
        assertTrue("first computation should start", firstStarted.await(2, TimeUnit.SECONDS))

        preview.request(
            compute = { false },
            onResult = {
                results += "second:$it"
                secondDelivered.countDown()
            },
        )
        assertTrue("newest request must still be delivered", secondDelivered.await(2, TimeUnit.SECONDS))

        releaseFirst.countDown()
        assertFalse("superseded result must never be delivered", firstDelivered.await(300, TimeUnit.MILLISECONDS))
        assertEquals(listOf("second:false"), results.toList())
    }

    @Test
    fun cancelDropsPendingResult() {
        val preview = ManualCompactPreview(scope, Dispatchers.Default)
        val started = CountDownLatch(1)
        val release = CountDownLatch(1)
        val delivered = CountDownLatch(1)
        val results = CopyOnWriteArrayList<Boolean>()

        preview.request(
            compute = {
                started.countDown()
                release.await(2, TimeUnit.SECONDS)
                true
            },
            onResult = {
                results += it
                delivered.countDown()
            },
        )
        assertTrue(started.await(2, TimeUnit.SECONDS))
        preview.cancel()
        release.countDown()
        assertFalse("cancelled preview must not deliver", delivered.await(300, TimeUnit.MILLISECONDS))
        assertTrue(results.isEmpty())
    }

    @Test
    fun resultIsDeliveredOnTheScopeDispatcherAndCanRunAgainAfterCancel() {
        val preview = ManualCompactPreview(scope, Dispatchers.Default)
        val delivered = CountDownLatch(1)
        val value = AtomicReference<Boolean>()
        preview.request(
            compute = { true },
            onResult = {
                value.set(it)
                delivered.countDown()
            },
        )
        assertTrue(delivered.await(2, TimeUnit.SECONDS))
        assertEquals(true, value.get())

        // Cancelling an already-finished preview must not poison later requests.
        preview.cancel()
        val afterCancel = CountDownLatch(1)
        val deliveredAfterCancel = AtomicBoolean(false)
        preview.request(
            compute = { false },
            onResult = {
                deliveredAfterCancel.set(it)
                afterCancel.countDown()
            },
        )
        assertTrue(afterCancel.await(2, TimeUnit.SECONDS))
        assertEquals(false, deliveredAfterCancel.get())
    }
}
