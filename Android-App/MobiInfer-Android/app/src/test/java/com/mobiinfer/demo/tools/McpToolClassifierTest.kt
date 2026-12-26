package com.mobiinfer.demo.tools

import com.mobiinfer.demo.tools.McpToolClassifier.ExecutionDecision
import com.mobiinfer.demo.tools.McpToolClassifier.McpServerAccessPolicy
import com.mobiinfer.demo.tools.McpToolClassifier.McpToolAnnotations
import com.mobiinfer.demo.tools.McpToolClassifier.ToolRisk
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class McpToolClassifierTest {

    // -------------------------------------------------------------------------
    // Exhaustive fail-closed classification truth table
    // -------------------------------------------------------------------------

    @Test
    fun classify_isStrictlyFailClosedAcrossAllAnnotationCombinations() {
        // Missing annotations object -> MUTATING_OR_SENSITIVE
        assertEquals(ToolRisk.MUTATING_OR_SENSITIVE, McpToolClassifier.classify(null))

        val triState = listOf<Boolean?>(null, false, true)
        var readOnlyCount = 0
        var totalCases = 0

        for (readOnly in triState) {
            for (destructive in triState) {
                for (idempotent in triState) {
                    for (openWorld in triState) {
                        totalCases++
                        val annotations = McpToolAnnotations(
                            readOnlyHint = readOnly,
                            destructiveHint = destructive,
                            idempotentHint = idempotent,
                            openWorldHint = openWorld,
                        )
                        val expected = if (readOnly == true && destructive != true) {
                            readOnlyCount++
                            ToolRisk.READ_ONLY
                        } else {
                            ToolRisk.MUTATING_OR_SENSITIVE
                        }
                        assertEquals(
                            "Mismatch for readOnly=$readOnly, destructive=$destructive, " +
                                "idempotent=$idempotent, openWorld=$openWorld",
                            expected,
                            McpToolClassifier.classify(annotations),
                        )
                    }
                }
            }
        }

        // 3^4 = 81 total combinations; READ_ONLY holds only for readOnly=true & destructive in {null, false}
        // across all 3x3 idempotent/openWorld values => 1 * 2 * 3 * 3 = 18 combinations.
        assertEquals(81, totalCases)
        assertEquals(18, readOnlyCount)
    }

    @Test
    fun classify_contradictoryReadOnlyAndDestructiveFailsClosed() {
        val contradictory = McpToolAnnotations(
            readOnlyHint = true,
            destructiveHint = true,
            idempotentHint = true,
            openWorldHint = false,
        )
        assertEquals(ToolRisk.MUTATING_OR_SENSITIVE, McpToolClassifier.classify(contradictory))
    }

    // -------------------------------------------------------------------------
    // Visibility gating under McpServerAccessPolicy & taint consent gating
    // -------------------------------------------------------------------------

    @Test
    fun visibilityPolicy_hidesMutatingToolsByDefaultAndExposesOnlyWhenAllowWriteEnabled() {
        val defaultPolicy = McpServerAccessPolicy()
        assertFalse("Default policy must disable write tools", defaultPolicy.allowWriteTools)

        val writeEnabledPolicy = McpServerAccessPolicy(allowWriteTools = true)

        assertTrue(McpToolClassifier.isToolVisible(ToolRisk.READ_ONLY, defaultPolicy))
        assertFalse(McpToolClassifier.isToolVisible(ToolRisk.MUTATING_OR_SENSITIVE, defaultPolicy))

        assertTrue(McpToolClassifier.isToolVisible(ToolRisk.READ_ONLY, writeEnabledPolicy))
        assertTrue(McpToolClassifier.isToolVisible(ToolRisk.MUTATING_OR_SENSITIVE, writeEnabledPolicy))

        // Direct annotation overload also fails closed
        assertFalse(McpToolClassifier.isToolVisible(annotations = null, policy = defaultPolicy))
        assertTrue(
            McpToolClassifier.isToolVisible(
                annotations = McpToolAnnotations(readOnlyHint = true),
                policy = defaultPolicy,
            ),
        )
        assertFalse(
            McpToolClassifier.isToolVisible(
                annotations = McpToolAnnotations(readOnlyHint = true, destructiveHint = true),
                policy = defaultPolicy,
            ),
        )
    }

    @Test
    fun consentAndEvaluateCall_enforcesTaintAndWriteConfirmationInvariants() {
        // Untainted turn
        assertFalse(McpToolClassifier.requiresExplicitConsent(ToolRisk.READ_ONLY, taintedByUntrustedData = false))
        assertTrue(McpToolClassifier.requiresExplicitConsent(ToolRisk.MUTATING_OR_SENSITIVE, taintedByUntrustedData = false))

        // Tainted turn (after ingesting untrusted web/tool output): fail closed on ALL tool calls
        assertTrue(McpToolClassifier.requiresExplicitConsent(ToolRisk.READ_ONLY, taintedByUntrustedData = true))
        assertTrue(McpToolClassifier.requiresExplicitConsent(ToolRisk.MUTATING_OR_SENSITIVE, taintedByUntrustedData = true))

        val readOnlyAnn = McpToolAnnotations(readOnlyHint = true, destructiveHint = false)
        val mutatingAnn = McpToolAnnotations(readOnlyHint = false)
        val defaultPolicy = McpServerAccessPolicy(allowWriteTools = false)
        val writePolicy = McpServerAccessPolicy(allowWriteTools = true)

        assertEquals(
            ExecutionDecision.ALLOW_SILENT,
            McpToolClassifier.evaluateCall(readOnlyAnn, defaultPolicy, taintedByUntrustedData = false),
        )
        assertEquals(
            ExecutionDecision.REQUIRE_CONSENT,
            McpToolClassifier.evaluateCall(readOnlyAnn, defaultPolicy, taintedByUntrustedData = true),
        )
        assertEquals(
            ExecutionDecision.DENY_HIDDEN_BY_POLICY,
            McpToolClassifier.evaluateCall(mutatingAnn, defaultPolicy, taintedByUntrustedData = false),
        )
        assertEquals(
            ExecutionDecision.DENY_HIDDEN_BY_POLICY,
            McpToolClassifier.evaluateCall(null, defaultPolicy, taintedByUntrustedData = false),
        )
        assertEquals(
            ExecutionDecision.REQUIRE_CONSENT,
            McpToolClassifier.evaluateCall(mutatingAnn, writePolicy, taintedByUntrustedData = false),
        )
        assertEquals(
            ExecutionDecision.REQUIRE_CONSENT,
            McpToolClassifier.evaluateCall(mutatingAnn, writePolicy, taintedByUntrustedData = true),
        )
    }

    // -------------------------------------------------------------------------
    // Deterministic collision-resistant tool namespacing
    // -------------------------------------------------------------------------

    @Test
    fun namespaceToolName_cleanInputsProduceCanonicalHumanReadableNames() {
        val name = McpToolClassifier.namespaceToolName("github", "list_issues")
        assertEquals("mcp__github__list_issues", name)
        assertTrue(McpToolClassifier.isNamespacedMcpToolName(name))

        val hyphenName = McpToolClassifier.namespaceToolName("local-fs-1", "read-file_v2")
        assertEquals("mcp__local-fs-1__read-file_v2", hyphenName)
        assertTrue(McpToolClassifier.isNamespacedMcpToolName(hyphenName))

        // Exact 64-char clean input does NOT trigger truncation hash
        val slug = "a".repeat(20)
        val tool = "b".repeat(37) // 5 + 20 + 2 + 37 = 64
        val exact64 = McpToolClassifier.namespaceToolName(slug, tool)
        assertEquals("mcp__${slug}__${tool}", exact64)
        assertEquals(64, exact64.length)
        assertTrue(McpToolClassifier.isNamespacedMcpToolName(exact64))
    }

    @Test
    fun namespaceToolName_enforcesLengthCapAndPreventsCollisionsViaSha256Suffix() {
        // 1. Over-length inputs strictly capped at <= 64 chars with distinct SHA-256 suffixes
        val longSlug = "very-long-enterprise-mcp-server-identifier-alpha"
        val longToolA = "fetch_customer_billing_statement_records_by_account_id_v1"
        val longToolB = "fetch_customer_billing_statement_records_by_account_id_v2"

        val nsA = McpToolClassifier.namespaceToolName(longSlug, longToolA)
        val nsB = McpToolClassifier.namespaceToolName(longSlug, longToolB)
        assertTrue("Expected <= 64 chars, got ${nsA.length}: $nsA", nsA.length <= 64)
        assertTrue("Expected <= 64 chars, got ${nsB.length}: $nsB", nsB.length <= 64)
        assertTrue(McpToolClassifier.isNamespacedMcpToolName(nsA))
        assertTrue(McpToolClassifier.isNamespacedMcpToolName(nsB))
        assertNotEquals("Truncated distinct tool names MUST NOT collide", nsA, nsB)
        // Deterministic across repeated calls
        assertEquals(nsA, McpToolClassifier.namespaceToolName(longSlug, longToolA))

        // 2. Special characters / casing sanitization MUST NOT collide
        val variants = listOf(
            "srv" to "foo.bar",
            "srv" to "foo/bar",
            "srv" to "foo bar",
            "srv" to "foo_bar",
            "srv" to "Foo_Bar",
            "SRV" to "foo_bar",
            "srv" to "foo__bar",
        ).map { (s, t) -> McpToolClassifier.namespaceToolName(s, t) }

        for (v in variants) {
            assertTrue("Invalid namespaced name: $v", McpToolClassifier.isNamespacedMcpToolName(v))
            assertTrue("Exceeded 64 chars: $v", v.length <= 64)
        }
        assertEquals("All sanitized variants MUST produce unique names", variants.size, variants.toSet().size)

        // 3. Double-underscore boundary ambiguity MUST NOT collide
        val sepA = McpToolClassifier.namespaceToolName("a__b", "c")
        val sepB = McpToolClassifier.namespaceToolName("a", "b__c")
        val sepC = McpToolClassifier.namespaceToolName("a_b", "c")
        assertNotEquals(sepA, sepB)
        assertNotEquals(sepA, sepC)
        assertNotEquals(sepB, sepC)
        assertTrue(McpToolClassifier.isNamespacedMcpToolName(sepA))
        assertTrue(McpToolClassifier.isNamespacedMcpToolName(sepB))

        // 4. Empty / punctuation-only / Unicode inputs fall back safely and remain distinct
        val emptyA = McpToolClassifier.namespaceToolName("", "!!!")
        val emptyB = McpToolClassifier.namespaceToolName("   ", "???")
        val unicodeName = McpToolClassifier.namespaceToolName("中文服务", "查询天气")
        for (n in listOf(emptyA, emptyB, unicodeName)) {
            assertTrue("Expected valid fallback name, got: $n", McpToolClassifier.isNamespacedMcpToolName(n))
            assertTrue(n.length <= 64)
        }
        assertNotEquals(emptyA, emptyB)
        assertNotEquals(emptyA, unicodeName)
    }

    @Test
    fun namespaceToolName_preventsHashedVsUnhashedSpoofingAndTightensValidationRegex() {
        // An attacker supplying a raw tool name ending with the exact _<8hex> hash of another
        // modified pair MUST be re-hashed so it can never impersonate or collide with it.
        val modifiedName = McpToolClassifier.namespaceToolName("MyServer", "read")
        assertTrue(modifiedName.startsWith("mcp__myserver__read_"))
        val forgedTool = modifiedName.removePrefix("mcp__myserver__")
        val spoofAttempt = McpToolClassifier.namespaceToolName("myserver", forgedTool)

        assertNotEquals("Unhashed input MUST NOT impersonate hashed output", modifiedName, spoofAttempt)
        assertTrue(McpToolClassifier.isNamespacedMcpToolName(modifiedName))
        assertTrue(McpToolClassifier.isNamespacedMcpToolName(spoofAttempt))
        assertTrue(spoofAttempt.length <= 64)

        // Strict VALID_NAMESPACED_REGEX rejects double/leading/trailing underscores and extra separators.
        val malformedNames = listOf(
            "mcp_____a",
            "mcp__a__b__c",
            "mcp___a__b",
            "mcp__a___b",
            "mcp__a__b_",
            "mcp___a___b_",
            "mcp____b",
            "mcp__a__",
            "notmcp__a__b",
            "mcp__A__b",
            "mcp__a__b" + "c".repeat(60),
        )
        for (bad in malformedNames) {
            assertFalse("Expected regex rejection for '$bad'", McpToolClassifier.isNamespacedMcpToolName(bad))
        }
    }
}
