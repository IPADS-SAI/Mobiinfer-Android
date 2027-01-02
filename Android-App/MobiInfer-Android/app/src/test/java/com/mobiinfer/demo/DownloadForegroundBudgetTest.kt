package com.mobiinfer.demo

import java.util.concurrent.TimeUnit
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test

class DownloadForegroundBudgetTest {
    private var now = 0L
    private val timers = mutableMapOf<Runnable, Long>()
    private val budget = DownloadForegroundBudget(
        now = { now },
        schedule = { task, delay -> timers[task] = now + delay },
        cancel = { timers.remove(it) },
    )
    private val events = mutableListOf<String>()
    private val lifetime = DownloadServiceLifetime(
        budget,
        removeForeground = { events.add("remove") },
        stopSelf = { events.add("stop $it") },
        cleanup = { events.add("cleanup") },
    )

    @Test
    fun timeoutAlwaysStopsBeforeCleanupEvenWhenAlreadyClosingOrNotPromoted() {
        lifetime.onTimeout(7)
        lifetime.onTimeout(8)
        lifetime.onDestroy()
        assertEquals(listOf("remove", "stop 7", "cleanup", "remove", "stop 8"), events)
        assertTrue(lifetime.closing)
        assertTrue(budget.blocked)
    }

    @Test
    fun newerPauseOrSecondStartCannotKeepExpiredServiceAlive() {
        lifetime.lastStartId = 42
        lifetime.onTimeout(41)
        assertEquals(listOf("remove", "stop 41", "stop 42", "cleanup"), events)
    }

    @Test
    fun timeoutRacingDestructionRepeatsBothSystemCallsButNeverRepeatsCleanup() {
        lifetime.onDestroy()
        lifetime.onTimeout(3)
        assertEquals(listOf("cleanup", "remove", "stop 3"), events)
    }

    @Test
    fun removalFailureStillStopsAndReleasesOnce() {
        val session = DownloadServiceLifetime(
            budget,
            removeForeground = { throw SecurityException("denied") },
            stopSelf = { events.add("stop $it") },
            cleanup = { events.add("cleanup") },
        )
        assertThrows(SecurityException::class.java) { session.onTimeout(9) }
        session.onDestroy()
        assertEquals(listOf("stop 9", "cleanup"), events)
    }

    @Test
    fun slowOrFailingCleanupCannotDelayEitherSystemCall() {
        val session = DownloadServiceLifetime(
            budget,
            removeForeground = { events.add("remove") },
            stopSelf = { events.add("stop $it") },
            cleanup = {
                assertEquals(listOf("remove", "stop 9"), events)
                throw IllegalStateException("cleanup failed")
            },
        )
        assertThrows(IllegalStateException::class.java) { session.onTimeout(9) }
        assertTrue(session.closing)
        assertTrue(budget.blocked)
    }

    @Test
    fun timeoutRejectsRetriesAndInvalidatesAlreadyQueuedCommandsAcrossRecreation() {
        val submitted = mutableListOf<Int>()
        assertTrue(budget.submit { submitted.add(it) })
        val old = submitted.single()
        assertTrue(budget.accepts(old))
        lifetime.onTimeout(1)
        repeat(2) { assertFalse(budget.submit { submitted.add(it) }) }
        assertEquals(listOf(old), submitted)
        budget.onForeground()
        assertFalse(budget.accepts(old))
        assertTrue(budget.submit { submitted.add(it) })
        assertTrue(budget.accepts(submitted.last()))
        assertEquals(2, submitted.size)
    }

    @Test
    fun onlyFreshStartsCanLeaveARetiringInstanceAndOnlyOnce() {
        val tickets = mutableListOf<Int>()
        assertTrue(budget.submit { tickets.add(it) })
        lifetime.onTimeout(1)
        budget.onForeground()
        assertTrue(budget.submit { tickets.add(it) })
        assertFalse(lifetime.deferStart(tickets.first(), forwarded = false) { events.add("stale") })
        assertFalse(lifetime.deferStart(tickets.last(), forwarded = true) { events.add("loop") })
        assertTrue(lifetime.deferStart(tickets.last(), forwarded = false) { events.add("fresh") })
        assertEquals(listOf("remove", "stop 1", "cleanup"), events)
        repeat(2) { lifetime.onDestroy() }
        assertEquals(listOf("remove", "stop 1", "cleanup", "fresh"), events)
    }

    @Test
    fun sleepPastTheDeadlineCannotArmAnotherOwnerBeforeForegroundReset() {
        val old = Runnable { lifetime.onTimeout(1) }
        val next = Runnable { lifetime.onTimeout(2) }
        assertTrue(budget.started(old))
        now += TimeUnit.HOURS.toMillis(6)
        assertFalse(budget.started(next))
        assertTrue(budget.blocked)
        assertTrue(timers.isEmpty())
        budget.onForeground()
        assertTrue(budget.started(next))
        budget.onBackground()
        assertEquals(mapOf(next to now + TimeUnit.MINUTES.toMillis(345)), timers)
    }

    @Test
    fun backgroundSessionsShareOneDeadlineAndReturningToForegroundResetsIt() {
        val limit = TimeUnit.MINUTES.toMillis(345)
        val first = Runnable { lifetime.onTimeout(1) }
        val second = Runnable { lifetime.onTimeout(2) }
        budget.onForeground()
        budget.started(first)
        now += TimeUnit.HOURS.toMillis(8)
        assertTrue(timers.isEmpty())
        budget.onBackground()
        val start = now
        now += TimeUnit.HOURS.toMillis(2)
        budget.onBackground()
        assertEquals(start + limit, timers[first])
        budget.stopped(first)
        assertTrue(timers.isEmpty())
        now += TimeUnit.MINUTES.toMillis(20)
        budget.started(second)
        budget.stopped(first)
        assertEquals(now + limit - TimeUnit.HOURS.toMillis(2), timers[second])
        budget.onForeground()
        assertTrue(timers.isEmpty())
        budget.onBackground()
        assertEquals(now + limit, timers[second])
        now = timers.getValue(second)
        timers.keys.single().run()
        assertTrue(budget.blocked)
        assertEquals(listOf("remove", "stop 2", "cleanup"), events)
    }

    @Test
    fun exhaustedTimeBetweenTimerAndFinishRejectsRestartUntilForeground() {
        val task = Runnable { lifetime.onTimeout(4) }
        budget.started(task)
        now += TimeUnit.HOURS.toMillis(6)
        budget.stopped(task)
        assertFalse(budget.submit { error("unexpected restart") })
        assertTrue(timers.isEmpty())
        budget.onForeground()
        assertTrue(budget.submit { budget.accepts(it) })
    }

    @Test
    fun normalFinishDisarmsDeadlineAndKeepsNewDownloadsAvailable() {
        val task = Runnable { lifetime.onTimeout(4) }
        budget.started(task)
        now += 10_000
        budget.stopped(task)
        lifetime.onDestroy()
        assertNull(timers[task])
        assertEquals(listOf("cleanup"), events)
        assertFalse(budget.blocked)
        assertTrue(budget.submit { budget.accepts(it) })
    }
}
