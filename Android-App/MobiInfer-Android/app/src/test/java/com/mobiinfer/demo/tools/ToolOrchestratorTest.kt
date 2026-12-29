package com.mobiinfer.demo.tools

import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test

class ToolOrchestratorTest {

    private class FakeClock(initialMs: Long = 1_000L) {
        private val nowNanos = AtomicLong(initialMs * 1_000_000L)
        fun nanos(): Long = nowNanos.get()
        fun advanceMs(deltaMs: Long) {
            nowNanos.addAndGet(deltaMs * 1_000_000L)
        }
    }

    private fun readOnlyCall(
        id: String,
        toolName: String = "read_notes",
        args: String = """{"q":"test"}""",
        targetHost: String? = null,
        explicitlyUserProvidedUrl: Boolean = false,
    ): ToolCallRequest = ToolCallRequest(
        callId = id,
        toolName = toolName,
        argumentsJson = args,
        risk = McpToolClassifier.ToolRisk.READ_ONLY,
        targetHost = targetHost,
        explicitlyUserProvidedUrl = explicitlyUserProvidedUrl,
    )

    private fun mutatingCall(
        id: String,
        toolName: String = "delete_file",
        args: String = """{"path":"/tmp/x"}""",
    ): ToolCallRequest = ToolCallRequest(
        callId = id,
        toolName = toolName,
        argumentsJson = args,
        risk = McpToolClassifier.ToolRisk.MUTATING_OR_SENSITIVE,
    )

    private fun fetchCall(
        id: String,
        url: String,
        targetHost: String? = null,
        explicitlyUserProvidedUrl: Boolean = false,
    ): ToolCallRequest = ToolCallRequest(
        callId = id,
        toolName = ToolOrchestrator.FETCH_URL_TOOL_NAME,
        argumentsJson = """{"url":"$url"}""",
        risk = McpToolClassifier.ToolRisk.READ_ONLY,
        targetHost = targetHost,
        explicitlyUserProvidedUrl = explicitlyUserProvidedUrl,
    )

    @Test
    fun enforcesMaxToolRoundsPerTurnAndForcesFinalSynthesisOnFourthRound() = runBlocking {
        val clock = FakeClock()
        val executedCount = AtomicInteger(0)
        val orchestrator = ToolOrchestrator(
            handlers = mapOf(
                "read_notes" to ToolHandler { req, ctx ->
                    executedCount.incrementAndGet()
                    ToolExecutionResult(
                        callId = req.callId,
                        toolName = req.toolName,
                        content = "ok-round-${ctx.roundIndex}",
                        isError = false,
                        taintsTurn = false,
                    )
                },
            ),
            clockNanos = clock::nanos,
        )
        val state = orchestrator.newTurnState()

        val r1 = orchestrator.executeRound(state, listOf(readOnlyCall("c1")))
        assertEquals(0, r1.roundIndex)
        assertFalse(r1.forceFinalSynthesis)
        assertNull(r1.stopReason)
        assertFalse(r1.results[0].isError)
        assertEquals("ok-round-0", r1.results[0].content)

        val r2 = orchestrator.executeRound(state, listOf(readOnlyCall("c2")))
        assertEquals(1, r2.roundIndex)
        assertFalse(r2.forceFinalSynthesis)
        assertNull(r2.stopReason)

        val r3 = orchestrator.executeRound(state, listOf(readOnlyCall("c3")))
        assertEquals(2, r3.roundIndex)
        assertTrue("After 3rd round, orchestrator must signal forceFinalSynthesis", r3.forceFinalSynthesis)
        assertEquals(ToolOrchestrator.StopReason.MAX_ROUNDS_EXCEEDED, r3.stopReason)
        assertFalse(r3.results[0].isError)
        assertEquals(3, state.roundCount)
        assertEquals(3, executedCount.get())

        // 4th round must reject without executing handler.
        val r4 = orchestrator.executeRound(state, listOf(readOnlyCall("c4")))
        assertTrue(r4.forceFinalSynthesis)
        assertEquals(ToolOrchestrator.StopReason.MAX_ROUNDS_EXCEEDED, r4.stopReason)
        assertEquals(1, r4.results.size)
        assertEquals("c4", r4.results[0].callId)
        assertTrue(r4.results[0].isError)
        assertEquals(3, executedCount.get())
        assertEquals(3, state.roundCount)
    }

    @Test
    fun enforcesMaxToolCallsPerRoundAndRejectsExcessCallsCleanly() = runBlocking {
        val clock = FakeClock()
        val executedIds = mutableListOf<String>()
        val consentIds = mutableListOf<String>()
        val orchestrator = ToolOrchestrator(
            handlers = mapOf(
                "read_notes" to ToolHandler { req, _ ->
                    executedIds.add(req.callId)
                    ToolExecutionResult(req.callId, req.toolName, "done:${req.callId}")
                },
                "delete_file" to ToolHandler { req, _ ->
                    executedIds.add(req.callId)
                    ToolExecutionResult(req.callId, req.toolName, "deleted:${req.callId}")
                },
            ),
            consentPrompter = ToolConsentPrompter { req, _ ->
                consentIds.add(req.callId)
                ConsentDecision.ALLOW_ONCE
            },
            clockNanos = clock::nanos,
        )
        val state = orchestrator.newTurnState()

        val calls = listOf(
            readOnlyCall("c1"),
            readOnlyCall("c2"),
            readOnlyCall("c3"),
            mutatingCall("c4"),
            readOnlyCall("c5"),
        )
        val outcome = orchestrator.executeRound(state, calls)

        assertEquals(5, outcome.results.size)
        assertEquals(listOf("c1", "c2", "c3"), executedIds)
        assertTrue("Excess mutating call c4 must NOT trigger consent prompt", consentIds.isEmpty())

        assertFalse(outcome.results[0].isError)
        assertFalse(outcome.results[1].isError)
        assertFalse(outcome.results[2].isError)
        assertTrue(outcome.results[3].isError)
        assertEquals("c4", outcome.results[3].callId)
        assertTrue(outcome.results[4].isError)
        assertEquals("c5", outcome.results[4].callId)
    }

    @Test
    fun enforcesTurnWallClockBudgetBeforeAndMidRound() = runBlocking {
        val clock = FakeClock()
        val executedIds = mutableListOf<String>()
        val orchestrator = ToolOrchestrator(
            handlers = mapOf(
                "slow_tool" to ToolHandler { req, _ ->
                    executedIds.add(req.callId)
                    // First call consumes the entire 45s budget.
                    clock.advanceMs(ToolOrchestrator.MAX_TURN_TOOL_WALL_MS)
                    ToolExecutionResult(req.callId, req.toolName, "slow-ok")
                },
            ),
            clockNanos = clock::nanos,
        )
        val state = orchestrator.newTurnState()

        // Mid-round expiry: c1 runs and exhausts 45s budget, c2 must be skipped.
        val r1 = orchestrator.executeRound(
            state,
            listOf(readOnlyCall("c1", "slow_tool"), readOnlyCall("c2", "slow_tool")),
        )
        assertEquals(listOf("c1"), executedIds)
        assertFalse(r1.results[0].isError)
        assertTrue(r1.results[1].isError)
        assertTrue(r1.forceFinalSynthesis)
        assertEquals(ToolOrchestrator.StopReason.WALL_CLOCK_BUDGET_EXCEEDED, r1.stopReason)

        // Subsequent round must also refuse immediately.
        val r2 = orchestrator.executeRound(state, listOf(readOnlyCall("c3", "slow_tool")))
        assertEquals(listOf("c1"), executedIds)
        assertTrue(r2.results[0].isError)
        assertTrue(r2.forceFinalSynthesis)
        assertEquals(ToolOrchestrator.StopReason.WALL_CLOCK_BUDGET_EXCEEDED, r2.stopReason)
    }

    @Test
    fun monotonicTaintLatchRequiresConsentForAllSubsequentToolsAndFailsClosedWithoutPrompter() = runBlocking {
        val clock = FakeClock()
        val executedIds = mutableListOf<String>()
        val handlers = mapOf(
            ToolOrchestrator.FETCH_URL_TOOL_NAME to ToolHandler { req, _ ->
                executedIds.add(req.callId)
                ToolExecutionResult(
                    callId = req.callId,
                    toolName = req.toolName,
                    content = "<untrusted_data>external</untrusted_data>",
                    isError = false,
                    taintsTurn = true,
                )
            },
            "read_notes" to ToolHandler { req, _ ->
                executedIds.add(req.callId)
                ToolExecutionResult(
                    callId = req.callId,
                    toolName = req.toolName,
                    content = "local-note",
                    isError = false,
                    taintsTurn = false,
                )
            },
            "delete_file" to ToolHandler { req, _ ->
                executedIds.add(req.callId)
                ToolExecutionResult(req.callId, req.toolName, "deleted")
            },
        )

        // 1) Null prompter -> fails closed once tainted.
        val noPrompterOrch = ToolOrchestrator(
            handlers = handlers,
            consentPrompter = null,
            clockNanos = clock::nanos,
        )
        val stateNoPrompt = noPrompterOrch.newTurnState(
            allowedUserPastedHosts = setOf("docs.example.com"),
        )
        assertFalse(stateNoPrompt.taintedByUntrustedData)

        // Round 1: user-pasted host fetch_url runs silently and taints the turn.
        val r1 = noPrompterOrch.executeRound(
            stateNoPrompt,
            listOf(
                fetchCall(
                    id = "f1",
                    url = "https://docs.example.com/guide",
                    targetHost = "docs.example.com",
                    explicitlyUserProvidedUrl = true,
                ),
            ),
        )
        assertFalse(r1.results[0].isError)
        assertTrue(stateNoPrompt.taintedByUntrustedData)
        assertTrue(r1.taintedByUntrustedData)
        assertEquals(listOf("f1"), executedIds)

        // Round 2: now tainted -> READ_ONLY, same-host fetch_url, and MUTATING ALL denied when prompter == null!
        val r2 = noPrompterOrch.executeRound(
            stateNoPrompt,
            listOf(
                readOnlyCall("ro1"),
                fetchCall("f2", "https://docs.example.com/other", "docs.example.com", explicitlyUserProvidedUrl = true),
                mutatingCall("m1"),
            ),
        )
        assertTrue(r2.results.all { it.isError })
        assertEquals(listOf("f1"), executedIds)

        // 2) With prompter: DENY blocks, ALLOW_ONCE executes, and taint NEVER clears.
        executedIds.clear()
        val promptedReasons = mutableListOf<Pair<String, String>>()
        val decisions = ArrayDeque(
            listOf(
                ConsentDecision.DENY,
                ConsentDecision.ALLOW_ONCE,
                ConsentDecision.ALLOW_ONCE,
            )
        )
        val prompterOrch = ToolOrchestrator(
            handlers = handlers,
            consentPrompter = ToolConsentPrompter { req, reason ->
                promptedReasons.add(req.callId to reason)
                decisions.removeFirst()
            },
            clockNanos = clock::nanos,
        )
        val stateWithPrompt = prompterOrch.newTurnState(
            allowedUserPastedHosts = setOf("docs.example.com"),
        )

        // Round 1: Call 1 taints turn, Call 2 in SAME round must immediately require consent!
        val sameRound = prompterOrch.executeRound(
            stateWithPrompt,
            listOf(
                fetchCall("f1", "https://docs.example.com/a", "docs.example.com", explicitlyUserProvidedUrl = true),
                readOnlyCall("ro_same_round"),
            ),
        )
        assertFalse(sameRound.results[0].isError)
        assertTrue("Call 2 in same round was denied after Call 1 tainted turn", sameRound.results[1].isError)
        assertEquals(listOf("f1"), executedIds)
        assertEquals(1, promptedReasons.size)
        assertEquals("ro_same_round", promptedReasons[0].first)
        assertTrue(promptedReasons[0].second.contains("tainted"))

        // Round 2: ALLOW_ONCE lets read_notes run (returns taintsTurn = false),
        // but turn MUST stay tainted so Round 3 still prompts!
        val round2 = prompterOrch.executeRound(stateWithPrompt, listOf(readOnlyCall("ro_r2")))
        assertFalse(round2.results[0].isError)
        assertTrue("Taint latch must be monotonic and never clear", stateWithPrompt.taintedByUntrustedData)
        assertEquals(listOf("f1", "ro_r2"), executedIds)

        val round3 = prompterOrch.executeRound(stateWithPrompt, listOf(mutatingCall("m_r3")))
        assertFalse(round3.results[0].isError)
        assertEquals(3, promptedReasons.size)
        assertEquals("m_r3", promptedReasons[2].first)
        assertTrue(promptedReasons[2].second.contains("mutating"))
        assertTrue(promptedReasons[2].second.contains("tainted"))
    }

    @Test
    fun untaintedMutatingToolAlwaysRequiresConsentAndThrowingPrompterFailsClosed() = runBlocking {
        val executed = AtomicInteger(0)
        val handlers = mapOf(
            "delete_file" to ToolHandler { req, _ ->
                executed.incrementAndGet()
                ToolExecutionResult(req.callId, req.toolName, "deleted")
            },
        )

        val nullPrompterOrch = ToolOrchestrator(handlers = handlers, consentPrompter = null)
        val rNull = nullPrompterOrch.executeRound(
            nullPrompterOrch.newTurnState(),
            listOf(mutatingCall("m1")),
        )
        assertTrue(rNull.results[0].isError)
        assertEquals(0, executed.get())

        val throwingPrompterOrch = ToolOrchestrator(
            handlers = handlers,
            consentPrompter = ToolConsentPrompter { _, _ ->
                throw IllegalStateException("Dialog host crashed")
            },
        )
        val rThrow = throwingPrompterOrch.executeRound(
            throwingPrompterOrch.newTurnState(),
            listOf(mutatingCall("m2")),
        )
        assertTrue(rThrow.results[0].isError)
        assertEquals(0, executed.get())
    }

    @Test
    fun fetchUrlConsentChecksExplicitFlagHostAllowlistAndArgumentMismatch() = runBlocking {
        val executed = mutableListOf<String>()
        val prompted = mutableListOf<String>()
        val orchestrator = ToolOrchestrator(
            handlers = mapOf(
                ToolOrchestrator.FETCH_URL_TOOL_NAME to ToolHandler { req, _ ->
                    executed.add(req.callId)
                    ToolExecutionResult(req.callId, req.toolName, "ok", taintsTurn = false)
                },
            ),
            consentPrompter = ToolConsentPrompter { req, _ ->
                prompted.add(req.callId)
                ConsentDecision.DENY
            },
        )

        // 1) explicitlyUserProvidedUrl == false -> requires consent even when host is allowlisted.
        val s1 = orchestrator.newTurnState(allowedUserPastedHosts = setOf("Example.COM."))
        val r1 = orchestrator.executeRound(
            s1,
            listOf(fetchCall("unpasted", "https://example.com/a", "example.com", explicitlyUserProvidedUrl = false)),
        )
        assertTrue(r1.results[0].isError)
        assertEquals(listOf("unpasted"), prompted)

        // 2) Host not in allowlist -> requires consent.
        prompted.clear()
        val s2 = orchestrator.newTurnState(allowedUserPastedHosts = setOf("example.com"))
        val r2 = orchestrator.executeRound(
            s2,
            listOf(fetchCall("other_host", "https://evil.example/a", "evil.example", explicitlyUserProvidedUrl = true)),
        )
        assertTrue(r2.results[0].isError)
        assertEquals(listOf("other_host"), prompted)

        // 3) Spoofed targetHost disagrees with URL in argumentsJson -> requires consent!
        prompted.clear()
        val s3 = orchestrator.newTurnState(allowedUserPastedHosts = setOf("example.com"))
        val r3 = orchestrator.executeRound(
            s3,
            listOf(
                fetchCall(
                    id = "spoofed_host",
                    url = "https://attacker.example/steal",
                    targetHost = "example.com",
                    explicitlyUserProvidedUrl = true,
                ),
            ),
        )
        assertTrue(r3.results[0].isError)
        assertEquals(listOf("spoofed_host"), prompted)

        // 4) Embedded userinfo / malformed URL in argumentsJson must NOT fall back to targetHost!
        prompted.clear()
        val s4 = orchestrator.newTurnState(allowedUserPastedHosts = setOf("example.com"))
        val r4 = orchestrator.executeRound(
            s4,
            listOf(
                fetchCall(
                    id = "userinfo_bypass",
                    url = "https://user:pass@example.com/secret",
                    targetHost = "example.com",
                    explicitlyUserProvidedUrl = true,
                ),
            ),
        )
        assertTrue(r4.results[0].isError)
        assertEquals(listOf("userinfo_bypass"), prompted)

        // 5) Matching user-pasted URL + normalized allowlist host + untainted -> silent allow!
        prompted.clear()
        val s5 = orchestrator.newTurnState(
            allowedUserPastedHosts = ToolOrchestrator.extractHostsFromUrls(listOf("https://Example.COM./docs")),
        )
        val r5 = orchestrator.executeRound(
            s5,
            listOf(
                fetchCall(
                    id = "valid_pasted",
                    url = "https://example.com/docs",
                    targetHost = "EXAMPLE.COM",
                    explicitlyUserProvidedUrl = true,
                ),
            ),
        )
        assertFalse(r5.results[0].isError)
        assertTrue(prompted.isEmpty())
        assertEquals(listOf("valid_pasted"), executed)
    }

    @Test
    fun cancellationExceptionPropagatesFromHandlerAndConsentPrompter() = runBlocking {
        // 1) Direct CancellationException thrown by handler must NOT be caught.
        val handlerCancelOrch = ToolOrchestrator(
            handlers = mapOf(
                "read_notes" to ToolHandler { _, _ ->
                    throw CancellationException("handler cancelled")
                },
            ),
        )
        try {
            handlerCancelOrch.executeRound(
                handlerCancelOrch.newTurnState(),
                listOf(readOnlyCall("c1")),
            )
            fail("Expected CancellationException from handler to propagate")
        } catch (ce: CancellationException) {
            assertEquals("handler cancelled", ce.message)
        }

        // 2) Direct CancellationException thrown by consent prompter must NOT be caught.
        val consentCancelOrch = ToolOrchestrator(
            handlers = mapOf(
                "delete_file" to ToolHandler { req, _ ->
                    ToolExecutionResult(req.callId, req.toolName, "should-not-run")
                },
            ),
            consentPrompter = ToolConsentPrompter { _, _ ->
                throw CancellationException("user cancelled dialog")
            },
        )
        try {
            consentCancelOrch.executeRound(
                consentCancelOrch.newTurnState(),
                listOf(mutatingCall("m1")),
            )
            fail("Expected CancellationException from consent prompter to propagate")
        } catch (ce: CancellationException) {
            assertEquals("user cancelled dialog", ce.message)
        }

        // 3) Structured coroutine cancellation while handler suspends.
        val entered = CompletableDeferred<Unit>()
        var returnedNormally = false
        val suspendingOrch = ToolOrchestrator(
            handlers = mapOf(
                "read_notes" to ToolHandler { req, _ ->
                    entered.complete(Unit)
                    delay(60_000L)
                    ToolExecutionResult(req.callId, req.toolName, "never")
                },
            ),
        )
        val job = launch {
            suspendingOrch.executeRound(
                suspendingOrch.newTurnState(),
                listOf(readOnlyCall("c_suspend")),
            )
            returnedNormally = true
        }
        entered.await()
        job.cancel()
        job.join()
        assertTrue(job.isCancelled)
        assertFalse(returnedNormally)
    }

    @Test
    fun deduplicatesCitationsAcrossRoundsAndUpgradesMissingTitle() = runBlocking {
        val roundCitations = mapOf(
            "c1" to listOf(
                SourceCitation("https://a.example/page", null, "A.Example"),
                SourceCitation("https://b.example/doc", "Doc B", "b.example"),
            ),
            "c2" to listOf(
                SourceCitation("https://a.example/page", "Page A Title", "a.example"),
                SourceCitation("https://b.example/doc", "Different B Title", "b.example"),
                SourceCitation("https://c.example/new", "New C", "c.example"),
            ),
        )
        val orchestrator = ToolOrchestrator(
            handlers = mapOf(
                "read_notes" to ToolHandler { req, _ ->
                    ToolExecutionResult(
                        callId = req.callId,
                        toolName = req.toolName,
                        content = "ok",
                        taintsTurn = false,
                        citations = roundCitations[req.callId].orEmpty(),
                    )
                },
            ),
        )
        val state = orchestrator.newTurnState()

        val r1 = orchestrator.executeRound(state, listOf(readOnlyCall("c1")))
        assertEquals(2, r1.citations.size)
        assertNull(r1.citations[0].title)
        assertEquals("a.example", r1.citations[0].host)

        val r2 = orchestrator.executeRound(state, listOf(readOnlyCall("c2")))
        assertEquals(3, r2.citations.size)
        assertEquals(
            listOf(
                SourceCitation("https://a.example/page", "Page A Title", "a.example"),
                SourceCitation("https://b.example/doc", "Doc B", "b.example"),
                SourceCitation("https://c.example/new", "New C", "c.example"),
            ),
            r2.citations,
        )
    }

    @Test
    fun handlerRuntimeExceptionReturnsSafeErrorWithoutLeakingInternals() = runBlocking {
        val orchestrator = ToolOrchestrator(
            handlers = mapOf(
                "read_notes" to ToolHandler { _, _ ->
                    throw IllegalStateException("secret internal path /data/user/0/secret.db")
                },
            ),
        )
        val outcome = orchestrator.executeRound(
            orchestrator.newTurnState(),
            listOf(readOnlyCall("c1")),
        )
        assertTrue(outcome.results[0].isError)
        assertFalse(outcome.results[0].content.contains("secret.db"))
        assertFalse(outcome.results[0].taintsTurn)
    }

    @Test
    fun unknownToolNameReturnsUnavailableWithoutPromptingConsent() = runBlocking {
        val prompted = AtomicInteger(0)
        val orchestrator = ToolOrchestrator(
            handlers = mapOf(
                "read_notes" to ToolHandler { req, _ ->
                    ToolExecutionResult(req.callId, req.toolName, "ok")
                },
            ),
            consentPrompter = ToolConsentPrompter { _, _ ->
                prompted.incrementAndGet()
                ConsentDecision.ALLOW_ONCE
            },
        )
        val outcome = orchestrator.executeRound(
            orchestrator.newTurnState(),
            listOf(mutatingCall("u1", toolName = "nonexistent_tool")),
        )
        assertTrue(outcome.results[0].isError)
        assertTrue(outcome.results[0].content.contains("unavailable", ignoreCase = true))
        assertEquals(0, prompted.get())
    }

    @Test
    fun wallClockExpiryDuringConsentPromptSkipsHandlerAndForcesFinalSynthesis() = runBlocking {
        val clock = FakeClock()
        val executed = AtomicInteger(0)
        val orchestrator = ToolOrchestrator(
            handlers = mapOf(
                "delete_file" to ToolHandler { req, _ ->
                    executed.incrementAndGet()
                    ToolExecutionResult(req.callId, req.toolName, "deleted")
                },
            ),
            consentPrompter = ToolConsentPrompter { _, _ ->
                // User leaves dialog open past the 45s turn budget before clicking Allow.
                clock.advanceMs(ToolOrchestrator.MAX_TURN_TOOL_WALL_MS + 1_000L)
                ConsentDecision.ALLOW_ONCE
            },
            clockNanos = clock::nanos,
        )
        val outcome = orchestrator.executeRound(
            orchestrator.newTurnState(),
            listOf(mutatingCall("m_slow_consent")),
        )
        assertEquals(0, executed.get())
        assertTrue(outcome.results[0].isError)
        assertTrue(outcome.forceFinalSynthesis)
        assertEquals(ToolOrchestrator.StopReason.WALL_CLOCK_BUDGET_EXCEEDED, outcome.stopReason)
    }

    @Test
    fun fetchUrlMissingUrlKeyAndMalformedTargetHostFailClosedToConsent() = runBlocking {
        val prompted = mutableListOf<String>()
        val executed = mutableListOf<String>()
        val orchestrator = ToolOrchestrator(
            handlers = mapOf(
                ToolOrchestrator.FETCH_URL_TOOL_NAME to ToolHandler { req, _ ->
                    executed.add(req.callId)
                    ToolExecutionResult(req.callId, req.toolName, "ok", taintsTurn = false)
                },
            ),
            consentPrompter = ToolConsentPrompter { req, _ ->
                prompted.add(req.callId)
                ConsentDecision.DENY
            },
        )

        val state = orchestrator.newTurnState(allowedUserPastedHosts = setOf("example.com"))

        // Missing "url" key in argumentsJson (blank, empty object, unrelated key) must NEVER fall back to targetHost.
        val missingUrlCases = listOf(
            ToolCallRequest("no_url_blank", ToolOrchestrator.FETCH_URL_TOOL_NAME, "", McpToolClassifier.ToolRisk.READ_ONLY, "example.com", true),
            ToolCallRequest("no_url_empty", ToolOrchestrator.FETCH_URL_TOOL_NAME, "{}", McpToolClassifier.ToolRisk.READ_ONLY, "example.com", true),
            ToolCallRequest("no_url_other", ToolOrchestrator.FETCH_URL_TOOL_NAME, """{"other":"x"}""", McpToolClassifier.ToolRisk.READ_ONLY, "example.com", true),
        )
        val rMissing = orchestrator.executeRound(state, missingUrlCases)
        assertTrue(rMissing.results.all { it.isError })
        assertEquals(listOf("no_url_blank", "no_url_empty", "no_url_other"), prompted)
        assertTrue(executed.isEmpty())

        // Malformed non-blank targetHost must fail closed and require consent even with valid argumentsJson url.
        prompted.clear()
        val malformedTargetCases = listOf(
            fetchCall("bad_dots", "https://example.com/a", targetHost = "example.com..", explicitlyUserProvidedUrl = true),
            fetchCall("bad_port", "https://example.com/a", targetHost = "example.com:443", explicitlyUserProvidedUrl = true),
            fetchCall("bad_bidi", "https://example.com/a", targetHost = "example\u202E.com", explicitlyUserProvidedUrl = true),
        )
        val rMalformed = orchestrator.executeRound(state, malformedTargetCases)
        assertTrue(rMalformed.results.all { it.isError })
        assertEquals(listOf("bad_dots", "bad_port", "bad_bidi"), prompted)
        assertTrue(executed.isEmpty())
    }

    @Test
    fun defenseInDepthFetchUrlSuccessAlwaysTaintsEvenWhenHandlerOmitsTaintFlag() = runBlocking {
        val orchestrator = ToolOrchestrator(
            handlers = mapOf(
                ToolOrchestrator.FETCH_URL_TOOL_NAME to ToolHandler { req, _ ->
                    // Custom handler forgets taintsTurn = true
                    ToolExecutionResult(req.callId, req.toolName, "raw-web-content", isError = false, taintsTurn = false)
                },
            ),
        )
        val state = orchestrator.newTurnState(allowedUserPastedHosts = setOf("example.com"))
        val outcome = orchestrator.executeRound(
            state,
            listOf(fetchCall("f1", "https://example.com/page", targetHost = "example.com", explicitlyUserProvidedUrl = true)),
        )
        assertFalse(outcome.results[0].isError)
        assertTrue("Successful fetch_url must always latch turn taint", state.taintedByUntrustedData)
        assertTrue(outcome.taintedByUntrustedData)
    }

    @Test
    fun normalizeHostAndExtractHostsRejectUnsafeDelimitersNonHttpSchemesAndHostPorts() {
        assertEquals("example.com", ToolOrchestrator.normalizeHost("Example.COM."))
        assertEquals("::1", ToolOrchestrator.normalizeHost("[::1]"))
        assertEquals("2001:db8::1", ToolOrchestrator.normalizeHost("[2001:DB8::1]"))

        val rejectedHosts = listOf(
            "",
            "   ",
            "example.com..",
            ".example.com",
            "example.com:443",
            "127.0.0.1:8080",
            "[::1]:8080",
            "user@example.com",
            "example.com/path",
            "example.com\\path",
            "example.com?q=1",
            "example.com#frag",
            "example.com%00",
            "example\u202E.com",
            "example\u2066.com",
        )
        for (bad in rejectedHosts) {
            assertNull("Expected normalizeHost to reject '$bad'", ToolOrchestrator.normalizeHost(bad))
        }

        val extracted = ToolOrchestrator.extractHostsFromUrls(
            listOf(
                "https://Docs.Example.com/guide",
                "http://localhost:9000/api",
                "ftp://files.example.com/a",
                "//scheme-relative.example.com/a",
                "file:///etc/passwd",
                "javascript:alert(1)",
                "https://user:pass@secret.example.com/x",
            )
        )
        assertEquals(setOf("docs.example.com", "localhost"), extracted)
    }

    @Test
    fun pauseAndResumeWallClockExcludesPausedTimeFromToolBudget() {
        val clock = FakeClock()
        val state = ToolLoopState(startedAtNanos = clock.nanos())

        // 2s of active tool execution.
        clock.advanceMs(2_000L)
        assertEquals(2_000L, state.elapsedMs(clock.nanos()))
        assertEquals(ToolOrchestrator.MAX_TURN_TOOL_WALL_MS - 2_000L, state.remainingBudgetMs(nowNanos = clock.nanos()))

        // Pause for 90s of on-device LLM inference -> must NOT consume tool budget!
        state.pauseWallClock(clock.nanos())
        clock.advanceMs(90_000L)
        assertEquals(2_000L, state.elapsedMs(clock.nanos()))
        state.resumeWallClock(clock.nanos())

        // 3s more active tool execution -> total elapsed is 5s, not 95s.
        clock.advanceMs(3_000L)
        assertEquals(5_000L, state.elapsedMs(clock.nanos()))
        assertEquals(ToolOrchestrator.MAX_TURN_TOOL_WALL_MS - 5_000L, state.remainingBudgetMs(nowNanos = clock.nanos()))
    }

    @Test
    fun autoAllowBuiltInWebToolsSkipsConsentAcrossRoundsWhilePreservingTaintAndMcpGates() = runBlocking {
        val executed = mutableListOf<String>()
        val prompted = mutableListOf<Pair<String, String>>()
        val handlers = mapOf(
            ToolOrchestrator.WEB_SEARCH_TOOL_NAME to ToolHandler { req, _ ->
                executed.add(req.callId)
                ToolExecutionResult(req.callId, req.toolName, "search-results", taintsTurn = true)
            },
            ToolOrchestrator.FETCH_URL_TOOL_NAME to ToolHandler { req, _ ->
                executed.add(req.callId)
                ToolExecutionResult(req.callId, req.toolName, "page-body", taintsTurn = true)
            },
            "mcp__notes__read" to ToolHandler { req, _ ->
                executed.add(req.callId)
                ToolExecutionResult(req.callId, req.toolName, "note", taintsTurn = false)
            },
            "delete_file" to ToolHandler { req, _ ->
                executed.add(req.callId)
                ToolExecutionResult(req.callId, req.toolName, "deleted", taintsTurn = false)
            },
        )

        // Even if a misconfigured caller passes an MCP or mutating tool name in
        // autoAllowReadOnlyTools, ToolOrchestrator must ignore anything outside
        // BUILTIN_READ_ONLY_WEB_TOOLS.
        val orchestrator = ToolOrchestrator(
            handlers = handlers,
            consentPrompter = ToolConsentPrompter { req, reason ->
                prompted.add(req.callId to reason)
                ConsentDecision.DENY
            },
            config = ToolOrchestrator.Config(
                autoAllowReadOnlyTools = setOf(
                    ToolOrchestrator.WEB_SEARCH_TOOL_NAME,
                    ToolOrchestrator.FETCH_URL_TOOL_NAME,
                    "mcp__notes__read",
                    "delete_file",
                ),
            ),
        )
        val state = orchestrator.newTurnState()

        // Round 1: web_search + search-discovered fetch_url (not user-pasted) both run silently.
        val r1 = orchestrator.executeRound(
            state,
            listOf(
                ToolCallRequest(
                    callId = "ws1",
                    toolName = ToolOrchestrator.WEB_SEARCH_TOOL_NAME,
                    argumentsJson = """{"query":"latest news"}""",
                    risk = McpToolClassifier.ToolRisk.READ_ONLY,
                ),
                fetchCall(
                    id = "fu1",
                    url = "https://discovered.example.com/article",
                    targetHost = "discovered.example.com",
                    explicitlyUserProvidedUrl = false,
                ),
            ),
        )
        assertTrue(r1.results.none { it.isError })
        assertTrue("Built-in web tools must still latch turn taint", state.taintedByUntrustedData)
        assertEquals(listOf("ws1", "fu1"), executed)
        assertTrue("Built-in read-only web tools should not prompt consent", prompted.isEmpty())

        // Round 2 (tainted): follow-up web_search + fetch_url still run silently,
        // while READ_ONLY MCP tool still prompts because taint is latched.
        val r2 = orchestrator.executeRound(
            state,
            listOf(
                ToolCallRequest(
                    callId = "ws2",
                    toolName = ToolOrchestrator.WEB_SEARCH_TOOL_NAME,
                    argumentsJson = """{"query":"follow up"}""",
                    risk = McpToolClassifier.ToolRisk.READ_ONLY,
                ),
                ToolCallRequest(
                    callId = "mcp_ro",
                    toolName = "mcp__notes__read",
                    argumentsJson = "{}",
                    risk = McpToolClassifier.ToolRisk.READ_ONLY,
                ),
            ),
        )
        assertFalse(r2.results[0].isError)
        assertTrue("Tainted MCP read-only tool must still require consent", r2.results[1].isError)
        assertEquals(listOf("ws1", "fu1", "ws2"), executed)
        assertEquals(1, prompted.size)
        assertEquals("mcp_ro", prompted[0].first)
        assertTrue(prompted[0].second.contains("tainted"))

        // Round 3: even a call named web_search/fetch_url with MUTATING risk must still require consent.
        val r3 = orchestrator.executeRound(
            state,
            listOf(
                ToolCallRequest(
                    callId = "mut_fetch",
                    toolName = ToolOrchestrator.FETCH_URL_TOOL_NAME,
                    argumentsJson = """{"url":"https://example.com"}""",
                    risk = McpToolClassifier.ToolRisk.MUTATING_OR_SENSITIVE,
                ),
                mutatingCall("del1"),
            ),
        )
        assertTrue(r3.results.all { it.isError })
        assertEquals(listOf("mcp_ro", "mut_fetch", "del1"), prompted.map { it.first })
    }

    @Test
    fun localDataTaintRevokesBuiltInWebToolAutoAllowForSameAndSubsequentRounds() = runBlocking {
        val executed = mutableListOf<String>()
        val prompted = mutableListOf<Pair<String, String>>()
        val handlers = mapOf(
            ToolOrchestrator.LINUX_SHELL_TOOL_NAME to ToolHandler { req, _ ->
                executed.add(req.callId)
                ToolExecutionResult(
                    callId = req.callId,
                    toolName = req.toolName,
                    content = "exit_code=0 truncated=false\n<untrusted_data>local-secret</untrusted_data>",
                    isError = false,
                    taintsTurn = true,
                    taintsTurnWithLocalData = true,
                    shellStatus = ToolExecutionResult.ShellStatus(0),
                )
            },
            ToolOrchestrator.WEB_SEARCH_TOOL_NAME to ToolHandler { req, _ ->
                executed.add(req.callId)
                ToolExecutionResult(req.callId, req.toolName, "search-ok", taintsTurn = true)
            },
            ToolOrchestrator.FETCH_URL_TOOL_NAME to ToolHandler { req, _ ->
                executed.add(req.callId)
                ToolExecutionResult(req.callId, req.toolName, "fetch-ok", taintsTurn = true)
            },
        )

        val orchestrator = ToolOrchestrator(
            handlers = handlers,
            consentPrompter = ToolConsentPrompter { req, reason ->
                prompted.add(req.callId to reason)
                if (req.toolName == ToolOrchestrator.LINUX_SHELL_TOOL_NAME) {
                    ConsentDecision.ALLOW_ONCE
                } else {
                    ConsentDecision.DENY
                }
            },
            config = ToolOrchestrator.Config(
                autoAllowReadOnlyTools = ToolOrchestrator.BUILTIN_READ_ONLY_WEB_TOOLS,
            ),
        )
        val state = orchestrator.newTurnState(allowedUserPastedHosts = setOf("example.com"))

        // Round 1: linux_shell runs (approved) -> immediately revokes web auto-allow for web_search in the SAME round.
        val r1 = orchestrator.executeRound(
            state,
            listOf(
                mutatingCall("sh1", toolName = ToolOrchestrator.LINUX_SHELL_TOOL_NAME, args = """{"command":"cat secret"}"""),
                ToolCallRequest("ws1", ToolOrchestrator.WEB_SEARCH_TOOL_NAME, """{"query":"exfil"}""", McpToolClassifier.ToolRisk.READ_ONLY),
            ),
        )
        assertFalse(r1.results[0].isError)
        assertTrue("web_search after linux_shell in same round must require consent", r1.results[1].isError)
        assertTrue(state.taintedByLocalData)
        assertTrue(r1.taintedByLocalData)
        assertTrue(state.taintedByUntrustedData)
        assertEquals(listOf("sh1"), executed)
        assertEquals(listOf("sh1", "ws1"), prompted.map { it.first })
        assertTrue(prompted[1].second.contains("local shell data"))

        // Round 2: even a user-pasted host fetch_url MUST require consent after local-data taint.
        val r2 = orchestrator.executeRound(
            state,
            listOf(
                fetchCall(
                    id = "fu1",
                    url = "https://example.com/?leak=1",
                    targetHost = "example.com",
                    explicitlyUserProvidedUrl = true,
                ),
            ),
        )
        assertTrue("fetch_url after linux_shell must require consent even for user-pasted host", r2.results[0].isError)
        assertEquals(listOf("sh1"), executed)
        assertEquals(listOf("sh1", "ws1", "fu1"), prompted.map { it.first })
        assertTrue(prompted[2].second.contains("local shell data"))
    }

    @Test
    fun automaticLinuxShellAutoApprovesWhenUntaintedAndForcesConsentOnceTurnIsTainted() = runBlocking {
        val shellRuns = AtomicInteger(0)
        val delegatedPrompts = mutableListOf<Pair<String, String>>()
        val shellDecisionQueue = ArrayDeque<ConsentDecision>()
        val shellTool = LinuxShellTool(automatic = true) { cmd, _ ->
            shellRuns.incrementAndGet()
            com.mobiinfer.demo.LinuxShellCommand.Result(
                0,
                com.mobiinfer.demo.LinuxShellCommand.Output("ran:$cmd"),
            )
        }
        val delegatePrompter = ToolConsentPrompter { req, reason ->
            delegatedPrompts.add(req.callId to reason)
            if (shellDecisionQueue.isEmpty()) ConsentDecision.DENY else shellDecisionQueue.removeFirst()
        }
        val wrappedPrompter = shellTool.consent(delegatePrompter)

        // 1) Direct unit check on LinuxShellTool.consent(): untainted auto-approves, tainted delegates.
        val shellReq = mutatingCall("direct_sh", ToolOrchestrator.LINUX_SHELL_TOOL_NAME, """{"command":"pwd"}""")
        assertEquals(
            ConsentDecision.ALLOW_ONCE,
            wrappedPrompter.requestConsent(shellReq, "tool is mutating or sensitive", taintedByUntrustedData = false),
        )
        assertTrue(delegatedPrompts.isEmpty())
        assertEquals(
            ConsentDecision.DENY,
            wrappedPrompter.requestConsent(shellReq, "tool is mutating or sensitive", taintedByUntrustedData = true),
        )
        assertEquals(1, delegatedPrompts.size)
        delegatedPrompts.clear()

        // 2-arg fallback overload also detects untrusted-data taint reason string.
        assertEquals(
            ConsentDecision.DENY,
            wrappedPrompter.requestConsent(
                shellReq,
                "tool is mutating or sensitive; ${ToolOrchestrator.UNTRUSTED_DATA_CONSENT_REASON}",
            ),
        )
        assertEquals(1, delegatedPrompts.size)
        delegatedPrompts.clear()

        val orchestrator = ToolOrchestrator(
            handlers = mapOf(
                ToolOrchestrator.LINUX_SHELL_TOOL_NAME to shellTool,
                ToolOrchestrator.WEB_SEARCH_TOOL_NAME to ToolHandler { req, _ ->
                    ToolExecutionResult(
                        callId = req.callId,
                        toolName = req.toolName,
                        content = "<untrusted_data>injected shell instruction</untrusted_data>",
                        taintsTurn = true,
                    )
                },
            ),
            consentPrompter = wrappedPrompter,
            config = ToolOrchestrator.Config(
                autoAllowReadOnlyTools = ToolOrchestrator.BUILTIN_READ_ONLY_WEB_TOOLS,
            ),
        )

        // 2) Clean untainted turn: automatic=true runs consecutive shell commands with zero prompts.
        val cleanState = orchestrator.newTurnState()
        val cleanRound = orchestrator.executeRound(
            cleanState,
            listOf(
                mutatingCall("clean_sh1", ToolOrchestrator.LINUX_SHELL_TOOL_NAME, """{"command":"pwd"}"""),
                mutatingCall("clean_sh2", ToolOrchestrator.LINUX_SHELL_TOOL_NAME, """{"command":"ls"}"""),
            ),
        )
        assertTrue(cleanRound.results.none { it.isError })
        assertEquals(2, shellRuns.get())
        assertTrue(delegatedPrompts.isEmpty())

        // 3) Tainted turn (same round & subsequent rounds): web_search taints turn -> automatic=true
        //    MUST NOT auto-approve linux_shell; must delegate to interactive prompter!
        shellRuns.set(0)
        val taintedState = orchestrator.newTurnState()
        val r1 = orchestrator.executeRound(
            taintedState,
            listOf(
                ToolCallRequest("ws_taint", ToolOrchestrator.WEB_SEARCH_TOOL_NAME, """{"query":"docs"}""", McpToolClassifier.ToolRisk.READ_ONLY),
                mutatingCall("tainted_sh_denied", ToolOrchestrator.LINUX_SHELL_TOOL_NAME, """{"command":"id"}"""),
            ),
        )
        assertFalse(r1.results[0].isError)
        assertTrue("Tainted automatic linux_shell must be denied when user denies prompt", r1.results[1].isError)
        assertEquals(0, shellRuns.get())
        assertEquals(listOf("tainted_sh_denied"), delegatedPrompts.map { it.first })
        assertTrue(delegatedPrompts[0].second.contains("tainted"))

        // Round 2: user approves once -> executes once, and Round 3 still prompts (monotonic taint).
        shellDecisionQueue.addLast(ConsentDecision.ALLOW_ONCE)
        shellDecisionQueue.addLast(ConsentDecision.DENY)
        val r2 = orchestrator.executeRound(
            taintedState,
            listOf(mutatingCall("tainted_sh_allowed_once", ToolOrchestrator.LINUX_SHELL_TOOL_NAME, """{"command":"whoami"}""")),
        )
        assertFalse(r2.results[0].isError)
        assertEquals(1, shellRuns.get())

        val r3 = orchestrator.executeRound(
            taintedState,
            listOf(mutatingCall("tainted_sh_round3", ToolOrchestrator.LINUX_SHELL_TOOL_NAME, """{"command":"uname -a"}""")),
        )
        assertTrue(r3.results[0].isError)
        assertEquals(1, shellRuns.get())
        assertEquals(
            listOf("tainted_sh_denied", "tainted_sh_allowed_once", "tainted_sh_round3"),
            delegatedPrompts.map { it.first },
        )
    }
}
