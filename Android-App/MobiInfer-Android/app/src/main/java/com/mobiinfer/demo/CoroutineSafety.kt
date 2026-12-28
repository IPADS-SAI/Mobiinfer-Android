package com.mobiinfer.demo

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.TimeoutCancellationException
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import java.io.IOException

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
 * Keeps a stream I/O failure from winning a simultaneous parent
 * cancellation race at a coroutine boundary.
 *
 * A failure remains visible while the coroutine is active. If cancellation has
 * already started, the failure is attached to a propagated CancellationException
 * so callers can finish their normal cancellation path without an uncaught
 * sibling exception. Programming errors always propagate.
 */
internal suspend fun <T> withCancellationRaceBoundary(block: suspend () -> T): T {
    val context = currentCoroutineContext()
    context.ensureActive()
    try {
        return block()
    } catch (failure: IOException) {
        // A Job's normal completion handler runs after this block unwinds.
        // Check the caller here, including cancellation while returning from IO.
        try {
            context.ensureActive()
        } catch (timeout: TimeoutCancellationException) {
            // withTimeoutOrNull identifies its own timeout by its coroutine.
            timeout.addSuppressed(failure)
            throw timeout
        } catch (ce: CancellationException) {
            throw CancellationException(
                "Coroutine cancelled while handling ${failure.javaClass.simpleName}",
            ).also {
                it.initCause(failure)
                it.addSuppressed(ce)
            }
        }
        throw failure
    }
}
