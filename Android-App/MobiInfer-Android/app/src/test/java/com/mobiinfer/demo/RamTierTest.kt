package com.mobiinfer.demo

import org.junit.Assert.assertEquals
import org.junit.Test

class RamTierTest {
    @Test
    fun usesOneFiveBandPolicyAtBoundaryValues() {
        assertEquals(RamTier.UNKNOWN, RamTier.fromBytes(0L))
        assertEquals(RamTier.RAM_LE_6G, RamTier.fromDecimalMb(6_000L))
        assertEquals(RamTier.RAM_8G, RamTier.fromDecimalMb(8_000L))
        assertEquals(RamTier.RAM_8G, RamTier.fromDecimalMb(10_000L))
        assertEquals(RamTier.RAM_12G, RamTier.fromDecimalMb(12_000L))
        assertEquals(RamTier.RAM_16G, RamTier.fromDecimalMb(16_000L))
        assertEquals(RamTier.RAM_24G_PLUS, RamTier.fromDecimalMb(24_000L))
    }

    @Test
    fun eightGbLongContextStaysAtTheSafeThirtyTwoKCap() {
        assertEquals(32_768, PrefillProgress.effectiveMaxContextSize(1_048_576, 8_000L))
        assertEquals(1_048_576, PrefillProgress.effectiveMaxContextSize(1_048_576, 16_000L))
    }
}
