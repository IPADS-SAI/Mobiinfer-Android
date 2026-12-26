package com.mobiinfer.demo

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class ModelCardUncensoredStateTest {

    @Test
    fun visibleOnlyOnInstalledSupportedHexagonNpuModels() {
        val qwen4Iq2 = requireNotNull(ModelInfo.findModelFor("qwen4-35b-a3b-iq2-nl-g16", RuntimeBackend.NPU_HEXAGON))
        val qwen4Iq4 = requireNotNull(ModelInfo.findModelFor("qwen4-35b-a3b-iq4-nl", RuntimeBackend.NPU_HEXAGON))
        val minicpm5 = requireNotNull(ModelInfo.findModelFor("minicpm5-15b-a2.5b-q3k-compact", RuntimeBackend.NPU_HEXAGON))
        val qwen35 = requireNotNull(ModelInfo.findModelFor("qwen35-35b-a3b-q2k", RuntimeBackend.NPU_HEXAGON))
        val minicpmV47 = requireNotNull(ModelInfo.findModelFor("minicpm-v-4_7", RuntimeBackend.NPU_HEXAGON))

        // Ready or update-available on Hexagon NPU -> visible (OFF by default).
        for (model in listOf(qwen4Iq2, qwen4Iq4, minicpm5, qwen35, minicpmV47)) {
            assertEquals(
                "${model.id} READY on NPU should show OFF pill",
                UncensoredPillVisualState.OFF,
                ModelCardUncensoredState.resolveVisualState(
                    model = model,
                    backend = RuntimeBackend.NPU_HEXAGON,
                    rowState = ModelRowState.READY,
                    familyStates = emptyMap(),
                )
            )
            assertEquals(
                "${model.id} UPDATE_AVAILABLE on NPU should show OFF pill",
                UncensoredPillVisualState.OFF,
                ModelCardUncensoredState.resolveVisualState(
                    model = model,
                    backend = RuntimeBackend.NPU_HEXAGON,
                    rowState = ModelRowState.UPDATE_AVAILABLE,
                    familyStates = emptyMap(),
                )
            )
        }

        // Not downloaded / downloading / paused on supported NPU models -> muted DISABLED_NOT_DOWNLOADED.
        for (model in listOf(qwen4Iq2, minicpm5, qwen35, minicpmV47)) {
            for (state in listOf(ModelRowState.NOT_DOWNLOADED, ModelRowState.DOWNLOADING, ModelRowState.PAUSED)) {
                assertEquals(
                    "${model.id} state=$state must show muted DISABLED_NOT_DOWNLOADED switch",
                    UncensoredPillVisualState.DISABLED_NOT_DOWNLOADED,
                    ModelCardUncensoredState.resolveVisualState(
                        model = model,
                        backend = RuntimeBackend.NPU_HEXAGON,
                        rowState = state,
                        familyStates = mapOf(ResidualAdapterManager.QWEN4.key to ResidualAdapterFamilyUi(enabled = true)),
                    )
                )
            }
        }

        // Non-NPU backend -> HIDDEN.
        for (backend in listOf(RuntimeBackend.GPU_VULKAN, RuntimeBackend.CPU, null)) {
            assertEquals(
                "backend=$backend must hide pill",
                UncensoredPillVisualState.HIDDEN,
                ModelCardUncensoredState.resolveVisualState(
                    model = qwen4Iq2,
                    backend = backend,
                    rowState = ModelRowState.READY,
                    familyStates = mapOf(ResidualAdapterManager.QWEN4.key to ResidualAdapterFamilyUi(enabled = true)),
                )
            )
        }

        // Unsupported LLM / image / TTS / retired models -> HIDDEN.
        val unsupported = ModelInfo.ALL_KNOWN_MODELS.filter {
            !ResidualAdapterManager.isApplicableModelId(it.id) || it.isImage || it.isTts || it.retired
        }
        assertTrue("Catalog should include unsupported / image / TTS models", unsupported.isNotEmpty())
        for (model in unsupported) {
            assertEquals(
                "${model.id} must NEVER display uncensored pill",
                UncensoredPillVisualState.HIDDEN,
                ModelCardUncensoredState.resolveVisualState(
                    model = model,
                    backend = RuntimeBackend.NPU_HEXAGON,
                    rowState = ModelRowState.READY,
                    familyStates = mapOf(
                        ResidualAdapterManager.QWEN4.key to ResidualAdapterFamilyUi(enabled = true),
                        ResidualAdapterManager.MINICPM5.key to ResidualAdapterFamilyUi(enabled = true),
                    ),
                )
            )
        }
        assertEquals(
            UncensoredPillVisualState.HIDDEN,
            ModelCardUncensoredState.resolveVisualState(null, RuntimeBackend.NPU_HEXAGON, ModelRowState.READY, emptyMap())
        )
    }

    @Test
    fun perFamilyStatesAreIsolatedAndSharedAcrossQuantTiersOfSameFamily() {
        val qwen4Iq2 = requireNotNull(ModelInfo.findModelFor("qwen4-35b-a3b-iq2-nl-g16", RuntimeBackend.NPU_HEXAGON))
        val qwen4Iq4 = requireNotNull(ModelInfo.findModelFor("qwen4-35b-a3b-iq4-nl", RuntimeBackend.NPU_HEXAGON))
        val minicpm5Q3k = requireNotNull(ModelInfo.findModelFor("minicpm5-15b-a2.5b-q3k-compact", RuntimeBackend.NPU_HEXAGON))
        val minicpm5Q40 = requireNotNull(ModelInfo.findModelFor("minicpm5-15b-a2.5b-q40", RuntimeBackend.NPU_HEXAGON))
        val qwen35 = requireNotNull(ModelInfo.findModelFor("qwen35-35b-a3b-q2k", RuntimeBackend.NPU_HEXAGON))

        val familyStates = mapOf(
            ResidualAdapterManager.QWEN4.key to ResidualAdapterFamilyUi(enabled = true, busy = false),
            ResidualAdapterManager.MINICPM5.key to ResidualAdapterFamilyUi(enabled = false, busy = true),
            ResidualAdapterManager.QWEN35.key to ResidualAdapterFamilyUi(enabled = false, busy = false),
        )

        // Both Qwen4 quant tiers reflect ON; MiniCPM5 reflects LOADING; Qwen3.5 reflects OFF.
        assertEquals(
            UncensoredPillVisualState.ON,
            ModelCardUncensoredState.resolveVisualState(qwen4Iq2, RuntimeBackend.NPU_HEXAGON, ModelRowState.READY, familyStates)
        )
        assertEquals(
            UncensoredPillVisualState.ON,
            ModelCardUncensoredState.resolveVisualState(qwen4Iq4, RuntimeBackend.NPU_HEXAGON, ModelRowState.READY, familyStates)
        )
        assertEquals(
            UncensoredPillVisualState.LOADING,
            ModelCardUncensoredState.resolveVisualState(minicpm5Q3k, RuntimeBackend.NPU_HEXAGON, ModelRowState.READY, familyStates)
        )
        assertEquals(
            UncensoredPillVisualState.LOADING,
            ModelCardUncensoredState.resolveVisualState(minicpm5Q40, RuntimeBackend.NPU_HEXAGON, ModelRowState.UPDATE_AVAILABLE, familyStates)
        )
        assertEquals(
            UncensoredPillVisualState.OFF,
            ModelCardUncensoredState.resolveVisualState(qwen35, RuntimeBackend.NPU_HEXAGON, ModelRowState.READY, familyStates)
        )

        // Switching to a NOT_DOWNLOADED sibling tier on Qwen4 shows muted DISABLED_NOT_DOWNLOADED without touching family state.
        assertEquals(
            UncensoredPillVisualState.DISABLED_NOT_DOWNLOADED,
            ModelCardUncensoredState.resolveVisualState(qwen4Iq4, RuntimeBackend.NPU_HEXAGON, ModelRowState.NOT_DOWNLOADED, familyStates)
        )
        assertEquals(
            UncensoredPillVisualState.DISABLED_NOT_DOWNLOADED,
            ModelCardUncensoredState.resolveVisualState(minicpm5Q40, RuntimeBackend.NPU_HEXAGON, ModelRowState.DOWNLOADING, familyStates)
        )
        assertEquals(
            UncensoredPillVisualState.DISABLED_NOT_DOWNLOADED,
            ModelCardUncensoredState.resolveVisualState(qwen35, RuntimeBackend.NPU_HEXAGON, ModelRowState.PAUSED, familyStates)
        )
    }

    @Test
    fun mergeVerifiedStatesPreservesInFlightBusyFamiliesAcrossRefresh() {
        val previous = mapOf(
            ResidualAdapterManager.QWEN4.key to ResidualAdapterFamilyUi(enabled = false, busy = true),
            ResidualAdapterManager.MINICPM5.key to ResidualAdapterFamilyUi(enabled = true, busy = false),
        )
        val verified = mapOf(
            ResidualAdapterManager.QWEN4.key to false,
            ResidualAdapterManager.MINICPM5.key to false, // e.g., file deleted on disk
            ResidualAdapterManager.QWEN35.key to true,
        )

        val merged = ModelCardUncensoredState.mergeVerifiedStates(
            verifiedByFamily = verified,
            activeBusyFamilies = setOf(ResidualAdapterManager.QWEN4.key),
            previousStates = previous,
        )

        // Busy family stays busy while in-flight download runs.
        assertTrue(merged[ResidualAdapterManager.QWEN4.key]?.busy == true)
        assertFalse(merged[ResidualAdapterManager.QWEN4.key]?.enabled == true)
        // Idle families update cleanly to freshly verified disk truth.
        assertEquals(ResidualAdapterFamilyUi(enabled = false, busy = false), merged[ResidualAdapterManager.MINICPM5.key])
        assertEquals(ResidualAdapterFamilyUi(enabled = true, busy = false), merged[ResidualAdapterManager.QWEN35.key])
    }

    @Test
    fun tierChipGroupShowsForMultiTierOrVisibleInlineUncensoredSwitch() {
        // Multi-tier family always shows the tier row, even when the switch is hidden.
        assertTrue(
            ModelCardUncensoredState.shouldShowTierChipGroup(
                isMultiTier = true,
                pillState = UncensoredPillVisualState.HIDDEN,
            )
        )
        // Single-tier family hides the tier row when the switch is hidden.
        assertFalse(
            ModelCardUncensoredState.shouldShowTierChipGroup(
                isMultiTier = false,
                pillState = UncensoredPillVisualState.HIDDEN,
            )
        )
        // Single-tier supported NPU model (e.g. MiniCPM-V-4.7) shows the row for both active and muted switch states.
        for (visibleState in listOf(
            UncensoredPillVisualState.DISABLED_NOT_DOWNLOADED,
            UncensoredPillVisualState.OFF,
            UncensoredPillVisualState.LOADING,
            UncensoredPillVisualState.ON,
        )) {
            assertTrue(
                ModelCardUncensoredState.shouldShowTierChipGroup(
                    isMultiTier = false,
                    pillState = visibleState,
                )
            )
            assertTrue(
                ModelCardUncensoredState.shouldShowTierChipGroup(
                    isMultiTier = true,
                    pillState = visibleState,
                )
            )
        }
    }
}
