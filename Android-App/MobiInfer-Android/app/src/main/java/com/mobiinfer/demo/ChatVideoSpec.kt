package com.mobiinfer.demo

/**
 * Generation parameters used by the chat-mode video path (selected model is a
 * Wan checkpoint and the prompt is typed into the conversation composer).
 */
internal data class ChatVideoSpec(
    val modelId: String,
    val defaultWidth: Int,
    val defaultHeight: Int,
    val frames: Int,
    val fps: Int,
    val steps: Int,
    val cfg: Float,
    val flowShift: Float,
    val sampleMethod: String,
    val usesTae: Boolean,
    val filePrefix: String,
)

internal object ChatVideoSpecs {
    const val WAN21_MODEL_ID = "sd-wan2.1-t2v-1.3b"
    const val WAN22_MODEL_ID = "sd-wan2.2-ti2v-5b-turbo"

    private const val SIZE_GRID = 32
    private const val MIN_SIDE = 256
    private const val MAX_SIDE = 1280
    private const val MAX_AREA = 1280L * 704L

    fun forModel(model: ModelInfo): ChatVideoSpec = if (model.id == WAN22_MODEL_ID || model.id == WAN21_MODEL_ID) {
        if (model.id == WAN22_MODEL_ID) {
            ChatVideoSpec(
                modelId = model.id,
                defaultWidth = 480,
                defaultHeight = 320,
                frames = 49,
                fps = 24,
                steps = 4,
                cfg = 1.0f,
                flowShift = 5.0f,
                sampleMethod = "euler",
                usesTae = true,
                filePrefix = "wan22",
            )
        } else {
            ChatVideoSpec(
                modelId = model.id,
                defaultWidth = 256,
                defaultHeight = 256,
                frames = 17,
                fps = 16,
                steps = 8,
                cfg = 6.0f,
                flowShift = 3.0f,
                sampleMethod = "euler",
                usesTae = false,
                filePrefix = "wan21",
            )
        }
    } else {
        throw IllegalArgumentException("unsupported video model: ${model.id}")
    }

    fun sanitizeSize(rawWidth: Int, rawHeight: Int): Pair<Int, Int> {
        var width = snapSide(rawWidth)
        var height = snapSide(rawHeight)
        val area = width.toLong() * height.toLong()
        if (area > MAX_AREA) {
            val scale = kotlin.math.sqrt(MAX_AREA.toDouble() / area.toDouble())
            width = snapSide(kotlin.math.floor(width * scale).toInt())
            height = snapSide(kotlin.math.floor(height * scale).toInt())
        }
        while (width.toLong() * height.toLong() > MAX_AREA) {
            if (width >= height) {
                width = (width - SIZE_GRID).coerceAtLeast(MIN_SIDE)
            } else {
                height = (height - SIZE_GRID).coerceAtLeast(MIN_SIDE)
            }
        }
        return width to height
    }

    private fun snapSide(value: Int): Int {
        val snapped = ((value + SIZE_GRID / 2) / SIZE_GRID) * SIZE_GRID
        return snapped.coerceIn(MIN_SIDE, MAX_SIDE)
    }
}