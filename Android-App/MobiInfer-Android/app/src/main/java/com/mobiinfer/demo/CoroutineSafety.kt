package com.mobiinfer.demo

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Job
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Like [kotlin.runCatching], but rethrows [CancellationException] so structured
 * coroutine cancellation is never accidentally swallowed inside `suspend`
 * functions or coroutine blocks.
 */
internal inline fun <T> runCatchingNonCancellation(block: () -> T): Result<T> =
    try {
        Result.success(block())
    } catch (ce: CancellationException) {
        throw ce
    } catch (t: Throwable) {
        Result.failure(t)
    }

/**
 * Keeps a non-cancellation stream failure from winning a simultaneous parent
 * cancellation race at a coroutine boundary.
 *
 * A failure remains visible while the coroutine is active. If cancellation has
 * already started, the failure is attached to a propagated CancellationException
 * so callers can finish their normal cancellation path without an uncaught
 * sibling exception.
 */
internal suspend fun <T> withCancellationRaceBoundary(block: suspend () -> T): T {
    val context = currentCoroutineContext()
    context.ensureActive()
    val cancellationRequested = AtomicBoolean(false)
    val completionHandle = context[Job]?.invokeOnCompletion { cause ->
        if (cause != null) cancellationRequested.set(true)
    }
    try {
        return try {
            block()
        } catch (ce: CancellationException) {
            throw ce
        } catch (failure: Exception) {
            if (cancellationRequested.get()) {
                throw cancellationExceptionFor(failure)
            }
            try {
                context.ensureActive()
            } catch (ce: CancellationException) {
                throw cancellationExceptionFor(failure, ce)
            }
            throw failure
        }
    } finally {
        completionHandle?.dispose()
    }
}

private fun cancellationExceptionFor(
    failure: Exception,
    cancellation: CancellationException? = null,
): CancellationException = CancellationException(
    "Coroutine cancelled while handling ${failure.javaClass.simpleName}",
).also {
    it.initCause(failure)
    if (cancellation != null) it.addSuppressed(cancellation)
}
