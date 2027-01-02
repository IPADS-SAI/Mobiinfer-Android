package com.mobiinfer.demo

import java.awt.image.BufferedImage
import java.io.ByteArrayOutputStream
import java.util.Base64
import javax.imageio.ImageIO
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Job
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withContext
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Test

/** Exercises the Log-free retention unit with the real bridge and request serializer. */
class VideoAttachmentHistoryTest {
    companion object {
        private const val MODEL_ID = "minicpm-o-5_5-iq3-nl-g16"

        private fun jpegFrame(index: Int, width: Int = 2, height: Int = 2): ByteArray {
            val image = BufferedImage(width, height, BufferedImage.TYPE_INT_RGB)
            for (y in 0 until height) for (x in 0 until width) {
                image.setRGB(x, y, ((index * 3 + 17) shl 16) or (x * 127 shl 8) or (y * 127))
            }
            return jpegBytes(image)
        }

        private fun jpegBytes(image: BufferedImage): ByteArray = ByteArrayOutputStream().use { output ->
            check(ImageIO.write(image, "jpg", output))
            output.toByteArray()
        }

        // Host codec exercises the production geometry policy; Android bitmap encoding
        // and the JNI prefill callback require device/instrumentation coverage.
        private fun resizeJpegForHost(bytes: ByteArray): ByteArray {
            val image = ImageIO.read(bytes.inputStream())
            val (width, height) = VideoFrameHistory.dimensions(image.width, image.height)
            if (width == image.width && height == image.height) return bytes
            val scaled = BufferedImage(width, height, BufferedImage.TYPE_INT_RGB)
            val graphics = scaled.createGraphics()
            try {
                graphics.drawImage(image, 0, 0, width, height, null)
            } finally {
                graphics.dispose()
            }
            return jpegBytes(scaled)
        }

        private fun serializedImages(request: LocalServerChatClient.ChatCompletionRequest): List<String> =
            "\"type\":\"image_url\",\"image_url\":\\{\"url\":\"([^\"]+)\"\\}"
                .toRegex().findAll(LocalServerChatClient.serializeChatRequest(request))
                .map { it.groupValues[1] }.toList()
    }

    private class Harness {
        val bridge = ServerFirstChatBridge()
        val prefilled = mutableListOf<ByteArray>()
        val progress = mutableListOf<Int>()

        suspend fun prefill(
            frames: List<ByteArray>,
            retainForHistory: Boolean = true,
            prefillFrame: (Int, ByteArray) -> ByteArray = { _, frame -> frame },
            prepareFrame: (ByteArray) -> ByteArray = ::resizeJpegForHost,
            onProgress: suspend (Int, Int) -> Unit = { _, _ -> },
        ) = VideoFrameHistory.prefillAndPublish(
            frames = frames,
            retainForHistory = retainForHistory,
            prefillFrame = { index, frame ->
                prefilled += frame.copyOf()
                prefillFrame(index, frame)
            },
            prepareFrame = prepareFrame,
            onProgress = { current, total ->
                assertEquals(frames.size, total)
                progress += current
                onProgress(current, total)
            },
            publishFrame = { bridge.addPendingImage(it) },
        )

        fun request(text: String, folding: Boolean = false) = bridge.buildTurnRequest(
            modelId = MODEL_ID, userText = text, maxTokens = 128,
            enableThinking = true, temperature = SamplingTemperature.DEFAULT,
            contextSize = 16_384,
            foldingPolicy = if (folding) ContextCompressionPolicy.DEFAULT else ContextCompressionPolicy.DISABLED,
        )

        fun completeTurn() {
            // Same bridge lifecycle as LlamaGenerationCoordinator.streamJniTurn.
            val (_, user) = request("Describe this video")
            bridge.commitTurn(user, "A person walks past a red car.")
        }
    }

    @Test
    fun videoFramesSurviveInTheSerializedFollowUp() = runBlocking {
        val h = Harness()
        val frames = List(3) { jpegFrame(it) }
        h.prefill(frames) { _, _ -> assertFalse(h.bridge.hasPendingImages()) }
        assertEquals(listOf(1, 2, 3), h.progress)
        h.completeTurn()
        val (followUp, _) = h.request("What is written on the car?", folding = true)
        val retained = serializedImages(followUp)
        assertEquals("Video frames must be in the next Server-First request", frames.size, retained.size)
        assertEquals(frames.map(ServerFirstChatBridge::encodeImageDataUri), retained)
        assertTrue(h.bridge.hasAnyImagesInConversation())
    }

    @Test
    fun completedSequencesKeepEveryFrameInOrderAtOneAndSixtyFourFrames() = runBlocking {
        for (count in listOf(1, VideoFrameExtractor.MAX_FRAMES)) {
            val h = Harness()
            val frames = List(count) { jpegFrame(it) }
            h.prefill(frames) { _, _ -> assertFalse(h.bridge.hasPendingImages()) }
            h.completeTurn()
            val (followUp, _) = h.request("What happened first?")
            assertEquals(frames.map(ServerFirstChatBridge::encodeImageDataUri), serializedImages(followUp))
        }
    }

    @Test
    fun serializedFollowUpHasBoundedDimensionsAndPreservesPrefillInputs() = runBlocking {
        val sizes = listOf(1920 to 1080, 960 to 540, 640 to 360, 1080 to 1920,
            540 to 960, 360 to 640, 640 to 480, 480 to 640, 1280 to 720, 720 to 1280)
        val h = Harness()
        val frames = sizes.mapIndexed { index, (width, height) -> jpegFrame(index, width, height) }
        h.prefill(frames)
        h.completeTurn()
        val (followUp, _) = h.request("Describe the last frame")
        val retained = serializedImages(followUp)
        assertEquals(frames.map { ServerFirstChatBridge.encodeImageDataUri(resizeJpegForHost(it)) }, retained)
        sizes.forEachIndexed { index, (width, height) ->
            assertArrayEquals(frames[index], h.prefilled[index])
            val stored = ImageIO.read(Base64.getDecoder().decode(retained[index].substringAfter(',')).inputStream())
            assertEquals(VideoFrameHistory.dimensions(width, height), stored.width to stored.height)
            assertTrue("Replay must not trigger native slicing", stored.width.toLong() * stored.height <= 448 * 448)
        }
    }

    @Test
    fun secondVideoTurnKeepsBothSequencesInOrder() = runBlocking {
        val h = Harness()
        val expected = mutableListOf<String>()
        repeat(2) { turn ->
            val frames = List(3) { jpegFrame(turn * 3 + it, 960, 540) }
            h.prefill(frames)
            expected += frames.map { ServerFirstChatBridge.encodeImageDataUri(resizeJpegForHost(it)) }
            val (request, user) = h.request("Describe video $turn")
            assertEquals(expected, serializedImages(request))
            h.bridge.commitTurn(user, "Video $turn description")
        }
        val (followUp, _) = h.request("Compare the two videos")
        assertEquals(expected, serializedImages(followUp))
    }

    @Test
    fun maximumLengthVideoSurvivesDefaultContextFoldingOnFollowUp() = runBlocking {
        val h = Harness()
        val frames = List(VideoFrameExtractor.MAX_FRAMES) { jpegFrame(it) }
        h.prefill(frames)
        h.completeTurn()
        val plan = h.bridge.planLandmarkCompaction(
            userText = "What happened first?", contextSize = 16_384,
            foldingPolicy = ContextCompressionPolicy.DEFAULT,
        )
        assertTrue(plan.turnsToSummarize.isEmpty())
        val (followUp, _) = h.request("What happened first?", folding = true)
        assertEquals(frames.map(ServerFirstChatBridge::encodeImageDataUri), serializedImages(followUp))
    }

    @Test
    fun failedPrefillDoesNotPublishAPartialSequence() = runBlocking {
        val h = Harness()
        val failure = IllegalStateException("prefill failed")
        val result = runCatching {
            h.prefill(List(3) { jpegFrame(it) }, prefillFrame = { index, frame ->
                if (index == 1) throw failure
                frame
            })
        }
        assertSame(failure, result.exceptionOrNull())
        assertEquals(2, h.prefilled.size)
        assertEquals(listOf(1), h.progress)
        assertFalse(h.bridge.hasPendingImages())
    }

    @Test
    fun cancelledProgressDoesNotPublishAPartialSequence() = runBlocking {
        val h = Harness()
        val failure = CancellationException("stopped")
        val result = runCatching {
            h.prefill(List(3) { jpegFrame(it) }) { current, _ ->
                if (current == 2) throw failure
            }
        }
        assertSame(failure, result.exceptionOrNull())
        assertEquals(2, h.prefilled.size)
        assertFalse(h.bridge.hasPendingImages())
    }

    @Test
    fun cancellingAfterLastProgressDoesNotPublishFrames() = runBlocking {
        val h = Harness()
        val result = runCatching {
            withContext(Job()) {
                h.prefill(List(3) { jpegFrame(it) }) { current, total ->
                    if (current == total) currentCoroutineContext()[Job]!!.cancel()
                }
            }
        }
        assertTrue(result.exceptionOrNull() is CancellationException)
        assertEquals(3, h.prefilled.size)
        assertFalse(h.bridge.hasPendingImages())
    }

    @Test
    fun historyEncodeFailureKeepsTheVideoTurnButPublishesNoFrames() = runBlocking {
        val h = Harness()
        val still = h.bridge.addPendingImage(jpegFrame(99))
        var encoded = 0
        h.prefill(List(3) { jpegFrame(it) }, prepareFrame = {
            if (++encoded == 2) throw IllegalStateException("history encode failed")
            resizeJpegForHost(it)
        })
        assertEquals(3, h.prefilled.size)
        assertEquals(listOf(1, 2, 3), h.progress)
        assertEquals(2, encoded) // no further history encodes after a failure
        val (request, _) = h.request("Describe")
        assertEquals(listOf(still), serializedImages(request))
    }

    @Test
    fun historyUsesTheEncodedFrameReturnedByPrefill() = runBlocking {
        val h = Harness()
        val source = byteArrayOf(1, 2, 3)
        val encoded = jpegFrame(42)
        h.prefill(listOf(source), prefillFrame = { _, _ -> encoded }, prepareFrame = {
            assertSame(encoded, it)
            it
        })
        assertArrayEquals(source, h.prefilled.single())
        h.completeTurn()
        val (followUp, _) = h.request("Describe")
        assertEquals(listOf(ServerFirstChatBridge.encodeImageDataUri(encoded)), serializedImages(followUp))
    }

    @Test
    fun nonDeferredPrefillSkipsHistoryEncodingAndPublication() = runBlocking {
        val h = Harness()
        val source = byteArrayOf(1, 2, 3)
        h.prefill(listOf(source), retainForHistory = false, prepareFrame = {
            error("Non-deferred prefill must not encode history")
        })
        assertArrayEquals(source, h.prefilled.single())
        assertEquals(listOf(1), h.progress)
        assertFalse(h.bridge.hasPendingImages())
    }

    @Test
    fun cancelledGenerationBeforeAnyReplyDoesNotCommitTheVideo() = runBlocking {
        val h = Harness()
        h.prefill(List(3) { jpegFrame(it) })
        val (_, user) = h.request("Describe")
        assertEquals(3, user.imageDataUris.size)
        h.bridge.commitTurn(user, "")
        val (followUp, _) = h.request("New question")
        assertFalse(h.bridge.hasAnyImagesInConversation())
        assertTrue(serializedImages(followUp).isEmpty())
    }
}
