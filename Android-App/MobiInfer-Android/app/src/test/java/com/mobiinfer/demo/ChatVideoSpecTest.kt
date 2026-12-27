package com.mobiinfer.demo

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class ChatVideoSpecTest {

    private fun wan22() = ModelInfo.ALL_KNOWN_MODELS.first { it.id == ChatVideoSpecs.WAN22_MODEL_ID }

    @Test
    fun wan22DefaultsMatchTurboSpec() {
        val spec = ChatVideoSpecs.forModel(wan22())
        assertEquals(480, spec.defaultWidth)
        assertEquals(320, spec.defaultHeight)
        assertEquals(49, spec.frames)
        assertEquals(24, spec.fps)
        assertEquals(4, spec.steps)
        assertEquals(1.0f, spec.cfg, 0.0001f)
        assertEquals(5.0f, spec.flowShift, 0.0001f)
        assertTrue(spec.usesTae)
    }

    @Test
    fun sanitizeSnapsToGridAndClamps() {
        assertEquals(832 to 480, ChatVideoSpecs.sanitizeSize(832, 480))
        assertEquals(320 to 320, ChatVideoSpecs.sanitizeSize(320, 320))
        assertEquals(256 to 256, ChatVideoSpecs.sanitizeSize(100, 100))
        assertEquals(512 to 512, ChatVideoSpecs.sanitizeSize(500, 500))
        assertEquals(1104 to 800, ChatVideoSpecs.sanitizeSize(2000, 900))
    }

    @Test
    fun sanitizeNeverExceedsAreaCap() {
        val cap = 1280L * 704L
        val samples = listOf(1280 to 1280, 1280 to 704, 1000 to 1000, 704 to 1280, 500 to 1200, 1200 to 500)
        for ((w, h) in samples) {
            val (ow, oh) = ChatVideoSpecs.sanitizeSize(w, h)
            assertTrue("${w}x$h -> ${ow}x$oh", ow.toLong() * oh.toLong() <= cap)
            assertEquals(0, ow % 32)
            assertEquals(0, oh % 32)
            assertTrue(ow in 256..1280 && oh in 256..1280)
        }
    }
}