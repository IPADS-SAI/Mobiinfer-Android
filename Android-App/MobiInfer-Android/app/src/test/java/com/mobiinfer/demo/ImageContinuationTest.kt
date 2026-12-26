package com.mobiinfer.demo

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.flowOf
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertSame
import org.junit.Test

class ImageContinuationTest {
    @Test fun keepsPartialReplyOnServerFailure() = runBlocking {
        val error = LocalServerChatClient.LocalServerHttpException(500, "Compute error")
        val reply = StringBuilder()
        val failure = flow {
            emit("partial")
            throw error
        }.collectImageContinuation { reply.append(it) }
        assertSame(error, failure)
        assertEquals("partial", reply.toString())
    }

    @Test fun handlesFailureBeforeFirstToken() = runBlocking {
        val error = IllegalStateException("Generating")
        assertSame(error, flow<String> { throw error }.collectImageContinuation { error("unexpected token") })
    }

    @Test fun completesNormally() = runBlocking {
        val tokens = mutableListOf<String>()
        assertNull(flowOf("one", "two").collectImageContinuation { tokens.add(it) })
        assertEquals(listOf("one", "two"), tokens)
    }

    @Test(expected = CancellationException::class)
    fun propagatesCancellation() {
        runBlocking { flow<String> { throw CancellationException() }.collectImageContinuation {} }
    }

    @Test(expected = IllegalArgumentException::class)
    fun propagatesCollectorFailures() {
        runBlocking { flowOf("one").collectImageContinuation { throw IllegalArgumentException() } }
    }
}
