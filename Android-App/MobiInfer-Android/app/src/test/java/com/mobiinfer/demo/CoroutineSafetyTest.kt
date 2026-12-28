package com.mobiinfer.demo

import java.io.IOException
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test

class CoroutineSafetyTest {

    @Test
    fun returnsSuccessForNormalValueAndNull() {
        val intResult = runCatchingNonCancellation { 42 }
        assertTrue(intResult.isSuccess)
        assertEquals(42, intResult.getOrNull())

        val nullResult = runCatchingNonCancellation<String?> { null }
        assertTrue(nullResult.isSuccess)
        assertNull(nullResult.getOrNull())
    }

    @Test
    fun capturesOrdinaryExceptionsAsFailure() {
        val boom = IllegalStateException("expected failure")
        val runtimeResult = runCatchingNonCancellation<Int> { throw boom }
        assertTrue(runtimeResult.isFailure)
        assertSame(boom, runtimeResult.exceptionOrNull())

        val io = IOException("disk full")
        val checkedResult = runCatchingNonCancellation<Unit> { throw io }
        assertTrue(checkedResult.isFailure)
        assertSame(io, checkedResult.exceptionOrNull())
    }

    @Test
    fun rethrowsCancellationExceptionInsteadOfSwallowing() {
        val ce = CancellationException("cancelled")
        try {
            runCatchingNonCancellation<Unit> { throw ce }
            fail("Expected CancellationException to be rethrown")
        } catch (caught: CancellationException) {
            assertSame(ce, caught)
        }
    }

    @Test
    fun propagatesStructuredCoroutineCancellation() = runBlocking {
        val entered = CompletableDeferred<Unit>()
        var swallowed = false
        val job = launch {
            runCatchingNonCancellation {
                entered.complete(Unit)
                delay(60_000L)
            }.onFailure {
                swallowed = true
            }
        }
        entered.await()
        job.cancel()
        job.join()
        assertTrue(job.isCancelled)
        assertFalse(swallowed)
    }
}
