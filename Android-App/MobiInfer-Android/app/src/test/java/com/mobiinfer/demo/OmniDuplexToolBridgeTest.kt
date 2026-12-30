package com.mobiinfer.demo

import android.content.Intent
import android.provider.AlarmClock
import com.mobiinfer.demo.tools.SafeMathEvaluator
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import java.lang.reflect.Modifier
import java.util.concurrent.Callable
import java.util.concurrent.CyclicBarrier
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit

class OmniDuplexToolBridgeTest {
    @get:Rule
    val tempFolder = TemporaryFolder()

    @Test
    fun quotedClosingTagDoesNotEndToolCallOrExposePayload() {
        val raw = """Before <tool_call>{"name":"save_chat_note","arguments":{"content":"a </tool_call> b"}}</tool_call> After"""
        val parsed = OmniDuplexToolBridge.extractCompleteCalls(raw).single()
        assertEquals("save_chat_note", parsed.name)
        assertTrue(parsed.argumentsJson.contains("a </tool_call> b"))
        assertEquals("Before  After", OmniDuplexToolBridge.stripToolCallsForDisplay(raw))
        val partial = raw.substringBefore(" b")
        assertTrue(OmniDuplexToolBridge.extractCompleteCalls(partial).isEmpty())
        assertEquals("Before", OmniDuplexToolBridge.stripToolCallsForDisplay(partial))
    }

    @Test
    fun notePreviewShowsTitleAndFirstNonBlankLine() {
        assertEquals("Meeting notes\nSend the draft", OmniDuplexToolBridge.notePreview(
            "Meeting notes", "\n  Send the draft\nReview feedback",
        ))
    }

    @Test
    fun extractCompleteCalls_parsesSpokenPrefixAndToolCallJson() {
        val stream = """
            好的，我后台帮你记下来，咱们接着看。
            <tool_call>{"name":"save_chat_note","arguments":{"title":"购物清单","content":"- 牛奶\n- 咖啡豆"}}</tool_call>
        """.trimIndent()

        val calls = OmniDuplexToolBridge.extractCompleteCalls(stream)
        assertEquals(1, calls.size)
        assertEquals("save_chat_note", calls[0].name)
        assertTrue(calls[0].argumentsJson.contains("购物清单"))
        assertEquals(
            "好的，我后台帮你记下来，咱们接着看。",
            OmniDuplexToolBridge.stripToolCallsForDisplay(stream),
        )
    }

    @Test
    fun extractCompleteCalls_parsesMultipleToolCallsAndStripsTrailingPartialPrefix() {
        val multiStream = """
            好的，待办笔记和 WiFi 都帮你后台处理，咱们继续聊！
            <tool_call>{"name":"save_chat_note","arguments":{"title":"今日待办","content":"1. 评审 NPU 方案\n2. 购买咖啡豆"}}</tool_call>
            <tool_call>
            {"name":"copy_to_clipboard","arguments":{"text":"MobiInfer_5G","label":"WiFi"}}
            </tool_call>
            <tool_
        """.trimIndent()

        val calls = OmniDuplexToolBridge.extractCompleteCalls(multiStream)
        assertEquals(2, calls.size)
        assertEquals("save_chat_note", calls[0].name)
        assertTrue(calls[0].argumentsJson.contains("今日待办"))
        assertEquals("copy_to_clipboard", calls[1].name)
        assertTrue(calls[1].argumentsJson.contains("MobiInfer_5G"))
        assertTrue(calls[0].signature != calls[1].signature)

        assertEquals(
            "好的，待办笔记和 WiFi 都帮你后台处理，咱们继续聊！",
            OmniDuplexToolBridge.stripToolCallsForDisplay(multiStream),
        )
    }

    @Test
    fun stripToolCallsForDisplay_hidesInFlightPartialToolCall() {
        val partial = "没问题，正在查询<tool_call>{\"name\":\"web_search\",\"arg"
        assertEquals("没问题，正在查询", OmniDuplexToolBridge.stripToolCallsForDisplay(partial))
        assertEquals("好的，稍等", OmniDuplexToolBridge.stripToolCallsForDisplay("好的，稍等<tool"))
        assertEquals("温度 3 < 5 正常", OmniDuplexToolBridge.stripToolCallsForDisplay("温度 3 < 5 正常"))
    }

    @Test
    fun formatToolResponseJson_wrapsValidToolResponseBlock() {
        val block = OmniDuplexToolBridge.formatToolResponseJson(
            toolName = "get_device_status",
            ok = true,
            result = "2026-12-29 19:00:00, battery 98%",
        )
        assertTrue(block.contains("<tool_response>"))
        assertTrue(block.contains("</tool_response>"))
        assertTrue(block.contains("\"tool\":\"get_device_status\""))
    }

    @Test
    fun calculateRespectsPrecedenceParenthesesAndDecimalArithmetic() {
        val examples = mapOf(
            "2 + 3 * 4" to "14",
            "-(2 + 3) * -4" to "20",
            "8 / 4 / 2" to "1",
            "17 % 5 - 1" to "1",
            "-17 % 5" to "-2",
            "0.1 + .2" to "0.3",
            "(8.50 + 3.25) / 2" to "5.875",
            "  4. - -2.5  " to "6.5",
        )
        for ((expression, result) in examples) {
            assertEquals(expression, result, SafeMathEvaluator.evaluate(expression).toPlainString())
        }
    }

    @Test
    fun calculateRejectsMalformedOversizedDeepAndOutOfRangeExpressions() {
        val malformed = listOf(
            "", "1 +", "2(3)", "(3", "1..2", "2 ** 3", "1e2", "NaN",
            "(".repeat(33) + "1" + ")".repeat(33),
        )
        for (expression in malformed) {
            assertMathError(SafeMathEvaluator.Error.INVALID_EXPRESSION, expression)
        }
        assertMathError(SafeMathEvaluator.Error.DIVIDE_BY_ZERO, "12 / (1 - 1)")
        assertMathError(SafeMathEvaluator.Error.DIVIDE_BY_ZERO, "9 % -0.0")
        assertEquals("1", SafeMathEvaluator.evaluate("1" + " ".repeat(255)).toPlainString())
        assertMathError(SafeMathEvaluator.Error.TOO_LONG, "1" + " ".repeat(256))
        assertMathError(SafeMathEvaluator.Error.OVERFLOW, "9".repeat(128) + " * 2")
    }

    @Test
    fun setTimerLaunchesVisibleClockIntentWithTypedExtras() {
        val launches = mutableListOf<OmniDuplexToolBridge.ClockIntent>()
        clockIntent("set_timer", """{"seconds":86400,"label":"Tea"}""").launch { launches.add(it) }

        val intent = launches.single()
        assertEquals(AlarmClock.ACTION_SET_TIMER, intent.action)
        assertEquals(Intent.FLAG_ACTIVITY_NEW_TASK, intent.flags)
        assertEquals(mapOf(
            AlarmClock.EXTRA_LENGTH to 86400,
            AlarmClock.EXTRA_MESSAGE to "Tea",
            AlarmClock.EXTRA_SKIP_UI to false,
        ), intent.extras)
        assertEquals(1, clockIntent("set_timer", """{"seconds":1}""").extras[AlarmClock.EXTRA_LENGTH])
    }

    @Test
    fun setAlarmLaunchesVisibleClockIntentAndAcceptsMidnight() {
        val launches = mutableListOf<OmniDuplexToolBridge.ClockIntent>()
        clockIntent("set_alarm", """{"hour":23,"minute":59}""").launch { launches.add(it) }

        val intent = launches.single()
        assertEquals(AlarmClock.ACTION_SET_ALARM, intent.action)
        assertEquals(Intent.FLAG_ACTIVITY_NEW_TASK, intent.flags)
        assertEquals(mapOf(
            AlarmClock.EXTRA_HOUR to 23,
            AlarmClock.EXTRA_MINUTES to 59,
            AlarmClock.EXTRA_MESSAGE to "",
            AlarmClock.EXTRA_SKIP_UI to false,
        ), intent.extras)
        val midnight = clockIntent("set_alarm", """{"hour":0,"minute":0,"label":"Late flight"}""")
        assertEquals(0, midnight.extras[AlarmClock.EXTRA_HOUR])
        assertEquals(0, midnight.extras[AlarmClock.EXTRA_MINUTES])
        assertEquals("Late flight", midnight.extras[AlarmClock.EXTRA_MESSAGE])
    }

    @Test
    fun clockToolsRejectInvalidTypesAndRangesBeforeLaunch() {
        val examples = listOf(
            Triple("set_timer", "{}", "seconds"),
            Triple("set_timer", """{"seconds":0}""", "seconds"),
            Triple("set_timer", """{"seconds":86401}""", "seconds"),
            Triple("set_timer", """{"seconds":"60"}""", "seconds"),
            Triple("set_timer", """{"seconds":60.0}""", "seconds"),
            Triple("set_timer", """{"seconds":5000000000}""", "seconds"),
            Triple("set_timer", """{"seconds":1,"label":false}""", "label"),
            Triple("set_alarm", """{"hour":-1,"minute":10}""", "hour"),
            Triple("set_alarm", """{"hour":24,"minute":10}""", "hour"),
            Triple("set_alarm", """{"hour":7,"minute":60}""", "minute"),
            Triple("set_alarm", """{"hour":7,"minute":null}""", "minute"),
            Triple("set_alarm", """{"hour":7,"minute":true}""", "minute"),
        )
        val launches = mutableListOf<OmniDuplexToolBridge.ClockIntent>()
        for ((tool, args, badArgument) in examples) {
            val call = OmniDuplexToolBridge.extractCompleteCalls(
                """<tool_call>{"name":"$tool","arguments":$args}</tool_call>""",
            ).single()
            val failure = assertThrows(OmniDuplexToolBridge.ToolFailure::class.java) {
                clockIntent(call.name, call.argumentsJson).launch { launches.add(it) }
            }
            assertEquals(args, "invalid_argument", failure.code)
            assertEquals(args, badArgument, failure.argument)
        }
        assertTrue(launches.isEmpty())
    }

    @Test
    fun clockLaunchDenialIsStructured() {
        val intent = clockIntent("set_timer", """{"seconds":60}""")
        val failure = assertThrows(OmniDuplexToolBridge.ToolFailure::class.java) {
            intent.launch { throw SecurityException() }
        }
        assertEquals("clock_launch_denied", failure.code)
    }

    @Test
    fun malformedToolArgumentObjectsArePreservedForRejection() {
        for (args in listOf("null", "[]", "true", "\"\"", "\"{invalid}\"")) {
            val call = OmniDuplexToolBridge.extractCompleteCalls(
                """<tool_call>{"name":"get_device_status","arguments":$args}</tool_call>""",
            ).single()
            val failure = assertThrows(OmniDuplexToolBridge.ToolFailure::class.java) {
                OmniDuplexToolBridge.parseArguments(call.argumentsJson)
            }
            assertEquals("invalid_arguments", failure.code)
        }
        assertThrows(OmniDuplexToolBridge.ToolFailure::class.java) {
            OmniDuplexToolBridge.parseArguments("""{"seconds":1} trailing""")
        }
    }

    @Test
    fun turnClaimsBothInvocationAndActionIdentity() {
        val turn = OmniDuplexToolBridge.Turn(isCallActive = { true })
        turn.claim("model-1", "set_timer")
        assertEquals("duplicate_action", assertThrows(OmniDuplexToolBridge.ToolFailure::class.java) {
            turn.claim("fallback-2", "set_timer")
        }.code)
        assertEquals("duplicate_action", assertThrows(OmniDuplexToolBridge.ToolFailure::class.java) {
            turn.claim("model-1", "save_chat_note")
        }.code)
        turn.claim("fallback-2", "save_chat_note")
        OmniDuplexToolBridge.Turn(isCallActive = { true }).claim("model-1", "set_timer")
    }

    @Test
    fun concurrentModelAndFallbackClaimsHaveOneWinner() {
        val turn = OmniDuplexToolBridge.Turn(isCallActive = { true })
        val pool = Executors.newFixedThreadPool(2)
        val gate = CyclicBarrier(2)
        try {
            val claims = listOf("model", "fallback").map { invocationId ->
                pool.submit(Callable {
                    gate.await(5, TimeUnit.SECONDS)
                    try {
                        turn.claim(invocationId, "copy_to_clipboard")
                        "claimed"
                    } catch (failure: OmniDuplexToolBridge.ToolFailure) {
                        failure.code
                    }
                })
            }
            assertEquals(
                listOf("claimed", "duplicate_action"),
                claims.map { it.get(5, TimeUnit.SECONDS) }.sorted(),
            )
        } finally {
            pool.shutdownNow()
        }
    }

    @Test
    fun inactiveCallRejectsAClaimAndFailsTheFinalLivenessCheck() {
        var active = true
        val turn = OmniDuplexToolBridge.Turn(isCallActive = { active })
        turn.claim("model-1", "set_timer")
        active = false
        assertEquals("inactive_call", assertThrows(OmniDuplexToolBridge.ToolFailure::class.java) {
            turn.requireActive()
        }.code)
        assertEquals("inactive_call", assertThrows(OmniDuplexToolBridge.ToolFailure::class.java) {
            turn.claim("fallback-2", "save_chat_note")
        }.code)
    }

    @Test
    fun fetchUrlRequiresExactUrlInTrustedUserText() {
        val url = "https://example.com/menu"
        val args = JSONObject().put("url", url).put("explicitlyUserProvidedUrl", true)
        val unverified = listOf(
            "", "Read the menu", "https://example.com", "$url?other=1", "https://example.com/?next=$url",
        )
        for (userText in unverified) {
            val failure = assertThrows(OmniDuplexToolBridge.ToolFailure::class.java) {
                OmniDuplexToolBridge.requireExplicitFetchUrl(args, userText)
            }
            assertEquals("unverified_url", failure.code)
        }
        assertEquals(
            url,
            OmniDuplexToolBridge.requireExplicitFetchUrl(args, "Read <$url> for me"),
        )
        assertEquals("invalid_argument", assertThrows(OmniDuplexToolBridge.ToolFailure::class.java) {
            OmniDuplexToolBridge.requireExplicitFetchUrl(JSONObject().put("url", 123), "123")
        }.code)
    }

    private fun clockIntent(tool: String, arguments: String): OmniDuplexToolBridge.ClockIntent =
        OmniDuplexToolBridge.createClockIntent(tool, OmniDuplexToolBridge.parseArguments(arguments))

    private fun assertMathError(error: SafeMathEvaluator.Error, expression: String) {
        val failure = assertThrows(SafeMathEvaluator.EvaluationException::class.java) {
            SafeMathEvaluator.evaluate(expression)
        }
        assertEquals(expression, error, failure.error)
    }

    @Test
    fun duplexCall_defaultsPreserveSourceCompatibilityAndDynamicToggles() {
        val audioOnlyCall = OmniVoiceSession.DuplexCall(enableVision = false)
        assertFalse(audioOnlyCall.enableVision)
        assertEquals(OmniVoiceSession.DUPLEX_PROMPT, audioOnlyCall.systemPrompt)
        assertNull(audioOnlyCall.toolBridge)
        assertNull(audioOnlyCall.frameProvider)
        assertTrue(audioOnlyCall.active.get())
        assertFalse(audioOnlyCall.micMuted.get())
        assertFalse(audioOnlyCall.cameraEnabled.get())

        // Mid-call dynamic toggles work without recreating DuplexCall.
        audioOnlyCall.cameraEnabled.set(true)
        audioOnlyCall.micMuted.set(true)
        assertTrue(audioOnlyCall.cameraEnabled.get())
        assertTrue(audioOnlyCall.micMuted.get())

        val videoCall = OmniVoiceSession.DuplexCall(enableVision = true)
        assertTrue(videoCall.enableVision)
        assertTrue(videoCall.cameraEnabled.get())
        assertFalse(videoCall.micMuted.get())

        // Default callbacks are safe no-ops.
        videoCall.onConnecting()
        videoCall.onListening(120)
        videoCall.onSpeaking(OmniVoiceSession.DuplexTranscript().snapshot("你好", interrupted = true), 140)
        videoCall.onBargeIn()
        videoCall.onTurnCommitted("你好")
        videoCall.onToolRunning("get_device_status")
        videoCall.onToolCompleted("get_device_status", "98%", "battery 98%")
        videoCall.onAudioLevels(0.4f, 0.7f, true, true)
        videoCall.onVisionFrameSynced(3L, 86, 1)
    }

    @Test
    fun duplexCall_sendQuickPromptPreservesQueuedActionsAndRejectsWhenFullOrInactive() {
        val call = OmniVoiceSession.DuplexCall(enableVision = true)
        assertFalse(call.sendQuickPrompt("   "))

        assertTrue(call.sendQuickPrompt("  任务1  ", label = "OCR", requiresVision = true, requestId = 7))
        assertTrue(call.sendQuickPrompt("任务2"))
        assertTrue(call.sendQuickPrompt("任务3"))
        assertTrue(call.sendQuickPrompt("任务4"))
        assertFalse(call.sendQuickPrompt("任务5"))

        val drained = mutableListOf<OmniVoiceSession.QuickPrompt>()
        while (true) {
            val next = call.manualPromptQueue.tryReceive().getOrNull() ?: break
            drained.add(next)
        }
        assertEquals(listOf("任务1", "任务2", "任务3", "任务4"), drained.map { it.text })
        assertEquals("OCR", drained.first().label)
        assertEquals(7L, drained.first().requestId)
        assertTrue(drained.first().requiresVision)

        call.active.set(false)
        assertFalse(call.sendQuickPrompt("挂断后不应入队"))
    }

    @Test
    fun duplexAudioPhysicsHelpers_normalizeMicLevelsAndMergeLiveSubtitles() {
        assertEquals(0f, OmniVoiceSession.computeNormalizedMicLevel(rms = 0.08f, muted = true), 1e-6f)
        assertEquals(0f, OmniVoiceSession.computeNormalizedMicLevel(rms = 0f, muted = false), 1e-6f)
        val speakingLevel = OmniVoiceSession.computeNormalizedMicLevel(rms = 0.06f)
        assertTrue(speakingLevel in 0.4f..1.0f)

        // Cumulative live text extending committed chunk avoids duplication.
        assertEquals(
            "你好，我现在看到桌子上有一杯咖啡",
            OmniVoiceSession.mergeLiveSubtitle("你好，我现在看到", "你好，我现在看到桌子上有一杯咖啡"),
        )
        // Per-chunk live text appends cleanly to committed chunks.
        assertEquals(
            "你好，我现在看到桌子上有一杯咖啡",
            OmniVoiceSession.mergeLiveSubtitle("你好，我现在看到", "桌子上有一杯咖啡"),
        )
        // Slightly lagging peek never regresses already-committed text.
        assertEquals(
            "你好，我现在看到",
            OmniVoiceSession.mergeLiveSubtitle("你好，我现在看到", "你好"),
        )
    }

    @Test
    fun omniEngine_declaresNativeDuplexPeekLiveTextJniContract() {
        val cls = OmniEngine::class.java
        val nativePeek = cls.getDeclaredMethod(
            "nativeDuplexPeekLiveText",
            Long::class.javaPrimitiveType,
        )
        assertTrue(Modifier.isNative(nativePeek.modifiers))
        assertTrue(Modifier.isPrivate(nativePeek.modifiers))
        assertEquals(String::class.java, nativePeek.returnType)

        val publicPeek = cls.getDeclaredMethod("duplexPeekLiveText")
        assertTrue(Modifier.isPublic(publicPeek.modifiers))
        assertEquals(String::class.java, publicPeek.returnType)

        val nativeTranscribe = cls.getDeclaredMethod(
            "nativeTranscribeWav",
            Long::class.javaPrimitiveType,
            String::class.java,
            String::class.java,
            Int::class.javaPrimitiveType,
        )
        assertTrue(Modifier.isNative(nativeTranscribe.modifiers))
        assertTrue(Modifier.isPrivate(nativeTranscribe.modifiers))
        assertEquals(String::class.java, nativeTranscribe.returnType)

        val publicTranscribe = cls.getDeclaredMethod(
            "transcribeWav",
            File::class.java,
            String::class.java,
            Int::class.javaPrimitiveType,
        )
        assertTrue(Modifier.isPublic(publicTranscribe.modifiers))
        assertEquals(String::class.java, publicTranscribe.returnType)
    }

    @Test
    fun duplexSystemPrompt_enforcesBilingualLanguageMirroringAndToolCallFirst() {
        val prompt = OmniDuplexToolBridge.formatDuplexSystemPrompt()
        assertTrue(prompt.startsWith("语言规则（最高优先级）"))
        assertTrue(prompt.contains("Language rule (highest priority): ALWAYS match the user's spoken language."))
        assertTrue(prompt.endsWith("再次提醒：用户说中文时务必全程用中文回复，绝不切换成英文。"))
        val callIdx = prompt.indexOf("<tool_call>{\"name\":\"toggle_flashlight\",\"arguments\":{\"enabled\":true}}</tool_call>")
        val ackIdx = prompt.indexOf("好的，这就帮你打开手电筒。")
        assertTrue("Expected <tool_call> before spoken acknowledgement", callIdx in 0 until ackIdx)
        assertTrue("Compact bilingual prompt should stay well below the old 577-token English prompt", prompt.length < 1_300)
    }

    @Test
    fun spokenHardwareFallback_matchesTorchConfirmationsAndRejectsNegationsOrAmbiguity() {
        val onExamples = listOf(
            "好的，这就帮你打开手电筒。",
            "手电筒已经打开了。",
            "Sure, I'm turning on the flashlight for you now.",
            "The flashlight is now on.",
            "Switching on the flashlight right away!",
        )
        for (text in onExamples) {
            val parsed = OmniDuplexToolBridge.inferSpokenHardwareFallback(text)
            assertEquals(text, DuplexHardwareActionController.TOOL_TOGGLE_FLASHLIGHT, parsed?.name)
            assertEquals(text, """{"enabled":true}""", parsed?.argumentsJson)
            assertEquals(text, "spoken_fallback:toggle_flashlight:true", parsed?.signature)
        }

        val offExamples = listOf(
            "好的，已帮你关掉手电筒。",
            "手电筒已关闭。",
            "I've turned off the flashlight for you.",
            "The flashlight is now off.",
            "Switching off the flashlight.",
        )
        for (text in offExamples) {
            val parsed = OmniDuplexToolBridge.inferSpokenHardwareFallback(text)
            assertEquals(text, DuplexHardwareActionController.TOOL_TOGGLE_FLASHLIGHT, parsed?.name)
            assertEquals(text, """{"enabled":false}""", parsed?.argumentsJson)
            assertEquals(text, "spoken_fallback:toggle_flashlight:false", parsed?.signature)
        }

        val rejectedExamples = listOf(
            "",
            "今天天气真不错。",
            "抱歉，无法打开手电筒。",
            "我没有打开手电筒。",
            "手电筒开启失败，不能打开手电筒。",
            "Sorry, I couldn't turn on the flashlight.",
            "I'm unable to turn off the flashlight right now.",
            "I did not turn on the flashlight.",
            "I can help with turning on the flashlight or turning off the flashlight.",
            "我可以打开手电筒，也可以关闭手电筒。",
        )
        for (text in rejectedExamples) {
            assertNull("Expected null for: $text", OmniDuplexToolBridge.inferSpokenHardwareFallback(text))
        }
    }

    @Test
    fun zeroBacklogPacing_skipsIdleSilenceCapsAiContinuationAndGatesVision() {
        // 1. Initial call-open unit always pushes greeting/context + initial camera scene.
        val openPlan = OmniVoiceSession.planDuplexAudioUnitDispatch(
            isInitialOpenUnit = true,
            hasUserSpeech = false,
            trailingSilenceAfterSpeech = 0,
            modelSpeakingTurnActive = false,
            playbackAiSpeaking = false,
            pendingUnitsInEngine = 0,
            cameraEnabled = true,
            nowElapsedMs = 1_000L,
            lastVisionPushElapsedMs = 0L,
        )
        assertTrue(openPlan.pushAudio)
        assertTrue(openPlan.attachVision)

        // 2. Dead room silence when idle pushes nothing (in_flight == 0, 0% NPU/UFS load).
        val idlePlan = OmniVoiceSession.planDuplexAudioUnitDispatch(
            isInitialOpenUnit = false,
            hasUserSpeech = false,
            trailingSilenceAfterSpeech = 0,
            modelSpeakingTurnActive = false,
            playbackAiSpeaking = false,
            pendingUnitsInEngine = 0,
            cameraEnabled = true,
            nowElapsedMs = 2_000L,
            lastVisionPushElapsedMs = 1_000L,
        )
        assertFalse(idlePlan.pushAudio)
        assertFalse(idlePlan.attachVision)

        // 3. Speech onset after >= 2.5 s cooldown with 0 in-flight attaches fresh vision + arms 2 trailing silence units.
        val speechWithVision = OmniVoiceSession.planDuplexAudioUnitDispatch(
            isInitialOpenUnit = false,
            hasUserSpeech = true,
            trailingSilenceAfterSpeech = 0,
            modelSpeakingTurnActive = false,
            playbackAiSpeaking = false,
            pendingUnitsInEngine = 0,
            cameraEnabled = true,
            nowElapsedMs = 3_800L,
            lastVisionPushElapsedMs = 1_000L,
        )
        assertTrue(speechWithVision.pushAudio)
        assertTrue(speechWithVision.attachVision)

        // 4. Consecutive speech unit within 2.5 s cooldown (or while pendingUnitsInEngine > 0) skips vision.
        val speechCooldown = OmniVoiceSession.planDuplexAudioUnitDispatch(
            isInitialOpenUnit = false,
            hasUserSpeech = true,
            trailingSilenceAfterSpeech = 2,
            modelSpeakingTurnActive = false,
            playbackAiSpeaking = false,
            pendingUnitsInEngine = 0,
            cameraEnabled = true,
            nowElapsedMs = 4_800L,
            lastVisionPushElapsedMs = 3_800L,
        )
        assertTrue(speechCooldown.pushAudio)
        assertFalse(speechCooldown.attachVision)

        // 5. Post-speech trailing silence drains 2 -> 1 -> 0 without attaching vision, then stops at 0.
        val trail1 = OmniVoiceSession.planDuplexAudioUnitDispatch(
            isInitialOpenUnit = false,
            hasUserSpeech = false,
            trailingSilenceAfterSpeech = 2,
            modelSpeakingTurnActive = false,
            playbackAiSpeaking = false,
            pendingUnitsInEngine = 0,
            cameraEnabled = true,
            nowElapsedMs = 7_000L,
            lastVisionPushElapsedMs = 3_800L,
        )
        assertTrue(trail1.pushAudio)
        assertFalse(trail1.attachVision)
        assertTrue(trail1.trailingSilence)

        val trail2 = OmniVoiceSession.planDuplexAudioUnitDispatch(
            isInitialOpenUnit = false,
            hasUserSpeech = false,
            trailingSilenceAfterSpeech = 1,
            modelSpeakingTurnActive = false,
            playbackAiSpeaking = false,
            pendingUnitsInEngine = 0,
            cameraEnabled = true,
            nowElapsedMs = 8_000L,
            lastVisionPushElapsedMs = 3_800L,
        )
        assertTrue(trail2.pushAudio)
        assertFalse(trail2.attachVision)
        assertTrue(trail2.trailingSilence)

        // 6. With a full queue, mark the trailing cue for deferred submission.
        val blockedTrailing = OmniVoiceSession.planDuplexAudioUnitDispatch(
            isInitialOpenUnit = false,
            hasUserSpeech = false,
            trailingSilenceAfterSpeech = 1,
            modelSpeakingTurnActive = true,
            playbackAiSpeaking = true,
            pendingUnitsInEngine = 2,
            cameraEnabled = true,
            nowElapsedMs = 9_000L,
            lastVisionPushElapsedMs = 3_800L,
        )
        assertFalse(blockedTrailing.pushAudio)
        assertFalse(blockedTrailing.attachVision)
        assertTrue(blockedTrailing.trailingSilence)

        val aiContTick = OmniVoiceSession.planDuplexAudioUnitDispatch(
            isInitialOpenUnit = false,
            hasUserSpeech = false,
            trailingSilenceAfterSpeech = 0,
            modelSpeakingTurnActive = true,
            playbackAiSpeaking = true,
            pendingUnitsInEngine = 0,
            cameraEnabled = true,
            nowElapsedMs = 9_500L,
            lastVisionPushElapsedMs = 3_800L,
        )
        assertTrue(aiContTick.pushAudio)
        assertFalse(aiContTick.attachVision)
    }

    @Test
    fun preRollAndPerFrameLatency_stripStaleQueueWaitAndPreservePreRoll() {
        // Verify 3,200-sample (200 ms) circular pre-roll preserves exact chronological order across wrap-around.
        val preRoll = OmniVoiceSession.AudioPreRollRing(capacitySamples = 6)
        preRoll.write(floatArrayOf(1f, 2f, 3f, 4f))
        preRoll.write(floatArrayOf(5f, 6f, 7f, 8f))
        val out = FloatArray(10)
        val copied = preRoll.drainInto(out)
        assertEquals(6, copied)
        assertEquals(listOf(3f, 4f, 5f, 6f, 7f, 8f), out.take(6))
        assertEquals(0, preRoll.size)

        // Verify computeFrameInferenceMs strips multi-second FIFO queue wait while preserving E + P + D.
        val queuedFrame = OmniDuplexFrameResult(
            hasFrame = true,
            ok = true,
            userSeq = 2L,
            frameId = 9L,
            isSpeak = true,
            text = "你好",
            nPast = 240,
            msEncode = 230.0,
            msPrefill = 115.0,
            msDecode = 295.0,
            msTotal = 4_348.0,
            inFlight = 0,
        )
        assertEquals(525, OmniVoiceSession.computeFrameInferenceMs(queuedFrame))

        val zeroWaitFrame = queuedFrame.copy(msDecode = 525.0, msTotal = 525.0)
        assertEquals(525, OmniVoiceSession.computeFrameInferenceMs(zeroWaitFrame))
    }

    @Test
    fun duplexAudioPayloadAndLiveSubtitleRate_eliminateSilentVulkanApmContentionAndPollAt25Fps() {
        assertEquals(40L, OmniVoiceSession.LIVE_SUBTITLE_POLL_MS)

        val pcm = FloatArray(16_000) { 0.001f }
        val silence = FloatArray(pcm.size)
        // Silent mid-turn continuation tick while AI speech/playback is active on Vulkan0
        // omits PCM so DuplexPipeline skips APM on Vulkan0 while Token2Wav is synthesizing.
        assertNull(
            OmniVoiceSession.resolveDuplexUnitAudioPayload(
                audioUnit = pcm,
                silence = silence,
                wasInitialOpenUnit = false,
                hasUserSpeech = false,
                hasImageBytes = false,
                aiSpeechActive = true,
            ),
        )
        // Trailing silence, greeting, and vision refresh keep the timing cue as zero PCM.
        for ((initial, vision, aiSpeaking) in listOf(
            Triple(false, false, false),
            Triple(true, false, true),
            Triple(false, true, true),
        )) {
            val payload = OmniVoiceSession.resolveDuplexUnitAudioPayload(
                audioUnit = pcm,
                silence = silence,
                wasInitialOpenUnit = initial,
                hasUserSpeech = false,
                hasImageBytes = vision,
                aiSpeechActive = aiSpeaking,
            )
            assertTrue(payload === silence)
        }
        assertTrue(
            OmniVoiceSession.resolveDuplexUnitAudioPayload(
                audioUnit = pcm,
                silence = silence,
                wasInitialOpenUnit = false,
                hasUserSpeech = true,
                hasImageBytes = false,
                aiSpeechActive = true,
            ) === pcm,
        )
    }

    @Test
    fun welcomeCard_omniDuplexFlagDistinguishesFullDuplexHeroFromStandardCards() {
        val defaultCard = ChatMessage.WelcomeCard()
        assertFalse(defaultCard.isOmniDuplex)
        assertFalse(defaultCard.isTextOnly)
        assertFalse(defaultCard.isImageMode)
        assertFalse(defaultCard.isH3Video)

        val duplexCard = ChatMessage.WelcomeCard(isOmniDuplex = true)
        assertTrue(duplexCard.isOmniDuplex)
        assertFalse(defaultCard == duplexCard)
    }

    @Test
    fun resolveOmniVisionPath_prefersCompact16xQ8BeforeF16AndNeverAutoPicks256Token4xSimplexHead() {
        val dir = tempFolder.newFolder("omni-vision-priority")
        val visionDir = File(dir, "vision").apply { mkdirs() }
        val model = requireNotNull(ModelInfo.findModelFor("minicpm-o-5_5-iq3-nl-g16", RuntimeBackend.NPU_HEXAGON))
        val payload = ByteArray(128) { 1 }

        // Even if 256-token `vision-4x` simplex OCR heads sit in vision/, duplex never auto-picks them.
        File(visionDir, "MiniCPM-o-5-vision-4x-F16-pad4320.gguf").writeBytes(payload)
        File(visionDir, "MiniCPM-o-5-vision-4x-Q8_0-pad4320.gguf").writeBytes(payload)

        val f16Duplex = File(visionDir, "MiniCPM-o-5-vision-F16-pad4320.gguf").apply { writeBytes(payload) }
        assertEquals(f16Duplex.absolutePath, OmniVoiceSession.resolveOmniVisionPath(dir, model))
        assertFalse(model.isFastDuplexVisionPath(f16Duplex.absolutePath))

        val q8Duplex = File(visionDir, "MiniCPM-o-5-vision-Q8_0-pad4320.gguf").apply { writeBytes(payload) }
        assertEquals(q8Duplex.absolutePath, OmniVoiceSession.resolveOmniVisionPath(dir, model))
        assertTrue(model.isFastDuplexVisionPath(q8Duplex.absolutePath))
        assertEquals(f16Duplex.absolutePath, ModelStorage.resolveOmniVideoPath(dir, model, "f16"))
        assertEquals(q8Duplex.absolutePath, ModelStorage.resolveOmniVideoPath(dir, model, "q8_0"))

        val partial = File(q8Duplex.path + ".part").apply { writeBytes(payload) }
        assertEquals(f16Duplex.absolutePath, ModelStorage.resolveOmniVideoPath(dir, model, null))
        assertNull(ModelStorage.resolveOmniVideoPath(dir, model, "q8_0"))
        partial.delete()
        f16Duplex.delete()
        assertNull(ModelStorage.resolveOmniVideoPath(dir, model, "f16"))
    }

    @Test
    fun fastQ8DuplexVision_keepsVisionCadenceOutOfIdleAudioDispatch() {
        // Vision cadence no longer schedules microphone units, including for explicit refresh.
        val idle = OmniVoiceSession.planDuplexAudioUnitDispatch(
            isInitialOpenUnit = false,
            hasUserSpeech = false,
            trailingSilenceAfterSpeech = 0,
            modelSpeakingTurnActive = false,
            playbackAiSpeaking = false,
            pendingUnitsInEngine = 0,
            cameraEnabled = true,
            visionRefreshRequested = true,
            nowElapsedMs = 2_350L,
            lastVisionPushElapsedMs = 1_000L,
            fastDuplexVision1Hz = true,
        )
        assertFalse(idle.pushAudio)
        assertFalse(idle.attachVision)

        // 2. Backpressure guard: if 1 frame is still in flight, skip idle push (zero backlog).
        val backpressureSkip = OmniVoiceSession.planDuplexAudioUnitDispatch(
            isInitialOpenUnit = false,
            hasUserSpeech = false,
            trailingSilenceAfterSpeech = 0,
            modelSpeakingTurnActive = false,
            playbackAiSpeaking = false,
            pendingUnitsInEngine = 1,
            cameraEnabled = true,
            nowElapsedMs = 2_500L,
            lastVisionPushElapsedMs = 1_000L,
            fastDuplexVision1Hz = true,
        )
        assertFalse(backpressureSkip.pushAudio)
        assertFalse(backpressureSkip.attachVision)

        // 3. Camera off (voice-only mode) -> 0 idle pushes.
        val camOffSkip = OmniVoiceSession.planDuplexAudioUnitDispatch(
            isInitialOpenUnit = false,
            hasUserSpeech = false,
            trailingSilenceAfterSpeech = 0,
            modelSpeakingTurnActive = false,
            playbackAiSpeaking = false,
            pendingUnitsInEngine = 0,
            cameraEnabled = false,
            nowElapsedMs = 2_500L,
            lastVisionPushElapsedMs = 1_000L,
            fastDuplexVision1Hz = true,
        )
        assertFalse(camOffSkip.pushAudio)
        assertFalse(camOffSkip.attachVision)

        // 4. Continuous user speech with Q8_0 16x vision refreshes camera at 1.0 s (>= 950 ms) instead of 2.5 s.
        val speech1Hz = OmniVoiceSession.planDuplexAudioUnitDispatch(
            isInitialOpenUnit = false,
            hasUserSpeech = true,
            trailingSilenceAfterSpeech = 2,
            modelSpeakingTurnActive = false,
            playbackAiSpeaking = false,
            pendingUnitsInEngine = 0,
            cameraEnabled = true,
            nowElapsedMs = 2_000L,
            lastVisionPushElapsedMs = 1_000L,
            fastDuplexVision1Hz = true,
        )
        assertTrue(speech1Hz.pushAudio)
        assertTrue(speech1Hz.attachVision)

        // 5. While AI is speaking/playing out, camera watching pauses so AI speech gets 100% NPU+GPU.
        val aiPlaybackPaused = OmniVoiceSession.planDuplexAudioUnitDispatch(
            isInitialOpenUnit = false,
            hasUserSpeech = false,
            trailingSilenceAfterSpeech = 0,
            modelSpeakingTurnActive = false,
            playbackAiSpeaking = true,
            pendingUnitsInEngine = 0,
            cameraEnabled = true,
            nowElapsedMs = 3_000L,
            lastVisionPushElapsedMs = 1_000L,
            fastDuplexVision1Hz = true,
        )
        assertFalse(aiPlaybackPaused.pushAudio)
        assertFalse(aiPlaybackPaused.attachVision)
    }

    @Test
    fun duplexCallGenerationCounters_dropStalePreMuteAudioAndPreOffOrPreFlipFrames() {
        val call = OmniVoiceSession.DuplexCall(enableVision = true)
        assertEquals(0L, call.micGen.get())
        assertEquals(0L, call.camGen.get())

        // Toggling mute bumps micGen; no-op set does not bump.
        call.setMicMuted(false)
        assertEquals(0L, call.micGen.get())
        call.setMicMuted(true)
        assertTrue(call.micMuted.get())
        assertEquals(1L, call.micGen.get())
        assertTrue(
            OmniVoiceSession.isCapturedAudioStale(
                capturedMicGen = 0L,
                currentMicGen = call.micGen.get(),
                capturedMuted = false,
                currentMuted = call.micMuted.get(),
            ),
        )

        // Unmuting bumps micGen again; pre-mute unit with gen=0 remains stale even after unmute.
        call.setMicMuted(false)
        assertFalse(call.micMuted.get())
        assertEquals(2L, call.micGen.get())
        assertTrue(
            OmniVoiceSession.isCapturedAudioStale(
                capturedMicGen = 0L,
                currentMicGen = call.micGen.get(),
                capturedMuted = false,
                currentMuted = call.micMuted.get(),
            ),
        )
        assertFalse(
            OmniVoiceSession.isCapturedAudioStale(
                capturedMicGen = 2L,
                currentMicGen = call.micGen.get(),
                capturedMuted = false,
                currentMuted = call.micMuted.get(),
            ),
        )

        // Camera flip bumps camGen and invalidates in-flight pre-flip frames.
        val frame = OmniDuplexImage.RawRgb(byteArrayOf(1, 2, 3), 1, 1)
        val genBeforeFlip = call.camGen.get()
        assertTrue(
            OmniVoiceSession.isCapturedFrameValid(
                frame = frame,
                cameraEnabledNow = call.cameraEnabled.get(),
                camGenBeforeCapture = genBeforeFlip,
                camGenNow = call.camGen.get(),
            ),
        )
        assertEquals(1L, call.bumpCameraGeneration())
        assertFalse(
            OmniVoiceSession.isCapturedFrameValid(
                frame = frame,
                cameraEnabledNow = call.cameraEnabled.get(),
                camGenBeforeCapture = genBeforeFlip,
                camGenNow = call.camGen.get(),
            ),
        )

        // Turning camera off bumps camGen, clears visionRefreshRequested, and rejects pre-off frames.
        val genBeforeOff = call.camGen.get()
        call.setCameraEnabled(false)
        assertFalse(call.cameraEnabled.get())
        assertFalse(call.visionRefreshRequested.get())
        assertEquals(2L, call.camGen.get())
        assertFalse(
            OmniVoiceSession.isCapturedFrameValid(
                frame = frame,
                cameraEnabledNow = call.cameraEnabled.get(),
                camGenBeforeCapture = genBeforeOff,
                camGenNow = call.camGen.get(),
            ),
        )
    }
}
