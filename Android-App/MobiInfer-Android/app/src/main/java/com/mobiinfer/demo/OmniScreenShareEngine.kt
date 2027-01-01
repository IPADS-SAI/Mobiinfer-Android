package com.mobiinfer.demo

import android.app.Activity
import android.content.Context
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.PixelFormat
import android.hardware.display.DisplayManager
import android.hardware.display.VirtualDisplay
import android.media.ImageReader
import android.media.projection.MediaProjection
import android.media.projection.MediaProjectionManager
import android.os.Build
import android.os.Handler
import android.os.HandlerThread
import android.os.Looper
import android.os.SystemClock
import android.util.DisplayMetrics
import android.util.Log
import android.view.Display
import android.view.WindowManager
import androidx.annotation.MainThread
import androidx.annotation.WorkerThread
import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer
import kotlin.math.abs

/**
 * Supplies captured screen frames to an Omni duplex frame provider. Use a fresh consent result from
 * [MediaProjectionManager.createScreenCaptureIntent] for each call to [start].
 */
class OmniScreenShareEngine(
    context: Context,
    private val onProjectionStopped: () -> Unit = {},
) {
    private val appContext = context.applicationContext
    private val mainHandler = Handler(Looper.getMainLooper())
    private var session: Session? = null // Main thread only.

    private val frameLock = Any()
    private var frames: FrameBuffer? = null // Guarded by frameLock.
    private val captureLock = Any() // Serializes callers while JPEG encoding runs outside frameLock.

    /** Starts capture after service promotion. [onStarted] reports microphone promotion on the main thread. */
    @MainThread
    fun start(resultCode: Int, data: Intent, onStarted: (Result<Boolean>) -> Unit = {}) {
        check(Looper.myLooper() == Looper.getMainLooper())
        if (resultCode != Activity.RESULT_OK || session != null) {
            onStarted(Result.failure(IllegalStateException("Screen sharing requires a new consent result")))
            return
        }

        val current = Session()
        session = current
        OmniScreenShareService.startAndAwaitForeground(
            appContext,
            onStopped = { handleProjectionStopped(current, stopService = false) },
        ) { foreground ->
            if (session !== current) return@startAndAwaitForeground
            if (foreground.isFailure) {
                finish(current, stopService = false)
                onStarted(foreground)
                return@startAndAwaitForeground
            }
            val result = try {
                startProjection(current, resultCode, data)
                foreground
            } catch (error: RuntimeException) {
                finish(current)
                Result.failure(error)
            }
            onStarted(result)
        }
    }

    private fun startProjection(current: Session, resultCode: Int, data: Intent) {
        val manager = appContext.getSystemService(MediaProjectionManager::class.java)
        val projection = checkNotNull(manager.getMediaProjection(resultCode, data)) {
            "MediaProjection consent was not accepted"
        }
        current.projection = projection

        val thread = HandlerThread("OmniScreenShare").also { it.start() }
        current.thread = thread
        val readerHandler = Handler(thread.looper)
        current.readerHandler = readerHandler

        val callback = object : MediaProjection.Callback() {
            override fun onStop() {
                handleProjectionStopped(current)
            }

            override fun onCapturedContentResize(width: Int, height: Int) {
                if (session !== current || width <= 0 || height <= 0) return
                try {
                    resize(current, computeCaptureSize(width, height))
                } catch (error: RuntimeException) {
                    Log.w(TAG, "Could not resize screen capture", error)
                    handleProjectionStopped(current)
                }
            }
        }
        current.callback = callback
        projection.registerCallback(callback, mainHandler)

        val buffer = FrameBuffer(initialCaptureSize(), readerHandler)
        synchronized(frameLock) { frames = buffer }
        current.display = checkNotNull(
            projection.createVirtualDisplay(
                TAG,
                buffer.size.width,
                buffer.size.height,
                densityDpi,
                DisplayManager.VIRTUAL_DISPLAY_FLAG_AUTO_MIRROR,
                buffer.reader.surface,
                null,
                null,
            ),
        ) { "Could not create screen capture display" }
    }

    private val densityDpi: Int
        get() = appContext.resources.configuration.densityDpi

    @Suppress("DEPRECATION")
    private fun initialCaptureSize(): ScreenCaptureSize {
        val displays = appContext.getSystemService(DisplayManager::class.java)
        val display = checkNotNull(displays.getDisplay(Display.DEFAULT_DISPLAY))
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            val windowContext = appContext.createDisplayContext(display)
                .createWindowContext(WindowManager.LayoutParams.TYPE_APPLICATION, null)
            val windowManager = windowContext.getSystemService(WindowManager::class.java)
            val bounds = windowManager.maximumWindowMetrics.bounds
            return computeCaptureSize(bounds.width(), bounds.height())
        }
        val metrics = DisplayMetrics()
        display.getRealMetrics(metrics)
        return computeCaptureSize(metrics.widthPixels, metrics.heightPixels)
    }

    private fun resize(current: Session, size: ScreenCaptureSize) {
        val display = current.display ?: return
        val previous = synchronized(frameLock) { frames } ?: return
        if (size == previous.size) return

        val replacement = FrameBuffer(size, checkNotNull(current.readerHandler))
        try {
            synchronized(frameLock) {
                display.surface = null
                display.resize(size.width, size.height, densityDpi)
                display.surface = replacement.reader.surface
                frames = replacement
            }
        } catch (error: RuntimeException) {
            cleanUp("replacement image reader") { replacement.reader.close() }
            throw error
        }
        previous.reader.close()
    }

    private inner class FrameBuffer(val size: ScreenCaptureSize, handler: Handler) {
        val rgba = ByteArray(size.width * size.height * RGBA_BYTES_PER_PIXEL)
        val pixels: ByteBuffer = ByteBuffer.wrap(rgba)
        val thumbnail = ByteArray(SCREEN_THUMBNAIL_BYTES)
        val gate = ScreenFrameDiffGate()
        var hasFrame = false
        val reader: ImageReader = ImageReader.newInstance(size.width, size.height, PixelFormat.RGBA_8888, 2)

        init {
            reader.setOnImageAvailableListener({ drainImage(it) }, handler)
        }

        private fun drainImage(source: ImageReader) {
            synchronized(frameLock) {
                // A callback already queued for a replaced or closed reader cannot use its buffers.
                if (frames !== this) return
                try {
                    val image = source.acquireLatestImage() ?: return
                    try {
                        val plane = image.planes[0]
                        extractRowStrideSafeRgba(
                            plane.buffer,
                            size.width,
                            size.height,
                            plane.rowStride,
                            plane.pixelStride,
                            rgba,
                        )
                        writeScreenThumbnail(rgba, size, thumbnail)
                        hasFrame = true
                    } finally {
                        image.close()
                    }
                } catch (error: RuntimeException) {
                    hasFrame = false
                    Log.w(TAG, "Could not read screen capture", error)
                }
            }
        }
    }

    /** Returns an owned snapshot from the bounded capture surface. Call from a worker thread. */
    @WorkerThread
    internal fun captureLatestRgb(forceFresh: Boolean = false): OmniDuplexImage.RawRgb? =
        synchronized(captureLock) {
            synchronized(frameLock) {
                val latest = frames ?: return null
                val now = SystemClock.elapsedRealtime()
                if (!latest.hasFrame || !latest.gate.shouldEmit(latest.thumbnail, now, forceFresh)) return null
                val snapshot = packScreenRgb(latest.rgba, latest.size)
                latest.gate.markEmitted(latest.thumbnail, now)
                snapshot
            }
        }

    /**
     * Reads the newest available image. Returns null before the first image, after capture stops,
     * or while an unchanged screen is within the heartbeat interval. Call from a worker thread.
     */
    @WorkerThread
    fun captureLatestJpeg(forceFresh: Boolean = false, jpegQuality: Int = 82): ByteArray? =
        synchronized(captureLock) {
            require(jpegQuality in 0..100)
            var bitmap: Bitmap? = null
            try {
                val (frame, thumbnail) = synchronized(frameLock) {
                    val latest = frames ?: return null
                    if (!latest.hasFrame) return null
                    if (!latest.gate.shouldEmit(latest.thumbnail, SystemClock.elapsedRealtime(), forceFresh)) {
                        return null
                    }
                    val copy = Bitmap.createBitmap(latest.size.width, latest.size.height, Bitmap.Config.ARGB_8888)
                    bitmap = copy
                    latest.pixels.rewind()
                    copy.copyPixelsFromBuffer(latest.pixels)
                    latest to latest.thumbnail.copyOf()
                }

                val jpeg = ByteArrayOutputStream()
                if (!checkNotNull(bitmap).compress(Bitmap.CompressFormat.JPEG, jpegQuality, jpeg)) return null
                val bytes = jpeg.toByteArray()
                synchronized(frameLock) {
                    // Discard an encode that finished after a stop or a resize.
                    if (frames !== frame) return null
                    frame.gate.markEmitted(thumbnail, SystemClock.elapsedRealtime())
                }
                bytes
            } finally {
                bitmap?.recycle()
            }
        }

    /** Stops the current capture, if any. Safe to call again or before [start]. */
    @MainThread
    fun stop() {
        check(Looper.myLooper() == Looper.getMainLooper())
        session?.let { finish(it) }
    }

    @MainThread
    fun release() = stop()

    private fun handleProjectionStopped(current: Session, stopService: Boolean = true) {
        if (session !== current) return
        finish(current, stopService)
        onProjectionStopped()
    }

    private fun finish(current: Session, stopService: Boolean = true) {
        session = null
        val buffer = synchronized(frameLock) { frames.also { frames = null } }

        cleanUp("virtual display") { current.display?.release() }
        cleanUp("image reader") { buffer?.reader?.close() }
        current.projection?.let { projection ->
            cleanUp("projection callback") { current.callback?.let(projection::unregisterCallback) }
            cleanUp("media projection") { projection.stop() }
        }
        current.thread?.quitSafely()
        if (stopService) cleanUp("foreground service") { OmniScreenShareService.stop(appContext) }
    }

    private inline fun cleanUp(resource: String, block: () -> Unit) {
        try {
            block()
        } catch (error: RuntimeException) {
            Log.w(TAG, "Could not release screen sharing $resource", error)
        }
    }

    private class Session {
        var projection: MediaProjection? = null
        var callback: MediaProjection.Callback? = null
        var thread: HandlerThread? = null
        var readerHandler: Handler? = null
        var display: VirtualDisplay? = null
    }

    private companion object {
        const val TAG = "OmniScreenShare"
    }
}

internal data class ScreenCaptureSize(val width: Int, val height: Int)

internal const val OMNI_SCREEN_SHARE_MAX_EDGE = 896

private const val CAPTURE_ALIGNMENT = 8
private const val RGBA_BYTES_PER_PIXEL = 4
private const val SCREEN_THUMBNAIL_EDGE = 16
internal const val SCREEN_THUMBNAIL_BYTES = SCREEN_THUMBNAIL_EDGE * SCREEN_THUMBNAIL_EDGE

/** Scales down without upscaling, except for the minimum aligned size of eight pixels per side. */
internal fun computeCaptureSize(
    displayWidth: Int,
    displayHeight: Int,
    maxLongEdge: Int = OMNI_SCREEN_SHARE_MAX_EDGE,
): ScreenCaptureSize {
    require(displayWidth > 0 && displayHeight > 0)
    require(maxLongEdge >= CAPTURE_ALIGNMENT)
    val longEdge = maxOf(displayWidth, displayHeight)
    val targetLongEdge = minOf(longEdge, maxLongEdge)
    fun scaleAndAlign(side: Int): Int {
        val scaled = (side.toLong() * targetLongEdge / longEdge).toInt()
        return (scaled / CAPTURE_ALIGNMENT * CAPTURE_ALIGNMENT).coerceAtLeast(CAPTURE_ALIGNMENT)
    }
    return ScreenCaptureSize(scaleAndAlign(displayWidth), scaleAndAlign(displayHeight))
}

/** Copies visible RGBA pixels without reading row padding, including padding after the final row. */
internal fun extractRowStrideSafeRgba(
    source: ByteBuffer,
    width: Int,
    height: Int,
    rowStride: Int,
    pixelStride: Int,
    destination: ByteArray = ByteArray(width * height * RGBA_BYTES_PER_PIXEL),
): ByteArray {
    require(width > 0 && height > 0 && pixelStride == RGBA_BYTES_PER_PIXEL)
    val rowBytes = width * RGBA_BYTES_PER_PIXEL
    require(rowStride >= rowBytes && destination.size == rowBytes * height)
    require((height - 1L) * rowStride + rowBytes <= source.remaining())

    val input = source.duplicate()
    val start = input.position()
    if (rowStride == rowBytes) {
        input.get(destination)
    } else {
        for (row in 0 until height) {
            input.position(start + row * rowStride)
            input.get(destination, row * rowBytes, rowBytes)
        }
    }
    return destination
}

internal fun packScreenRgb(rgba: ByteArray, size: ScreenCaptureSize): OmniDuplexImage.RawRgb {
    val rgb = ByteArray(size.width * size.height * 3)
    var input = 0
    var output = 0
    while (output < rgb.size) {
        rgb[output++] = rgba[input]
        rgb[output++] = rgba[input + 1]
        rgb[output++] = rgba[input + 2]
        input += RGBA_BYTES_PER_PIXEL
    }
    return OmniDuplexImage.RawRgb(rgb, size.width, size.height)
}

internal fun writeScreenThumbnail(rgba: ByteArray, size: ScreenCaptureSize, destination: ByteArray) {
    // Sample each cell center. Fixed-point luma weights sum to 256.
    var index = 0
    for (row in 0 until SCREEN_THUMBNAIL_EDGE) {
        val y = (2 * row + 1) * size.height / (2 * SCREEN_THUMBNAIL_EDGE)
        for (column in 0 until SCREEN_THUMBNAIL_EDGE) {
            val x = (2 * column + 1) * size.width / (2 * SCREEN_THUMBNAIL_EDGE)
            val pixel = (y * size.width + x) * RGBA_BYTES_PER_PIXEL
            val red = rgba[pixel].toInt() and 0xff
            val green = rgba[pixel + 1].toInt() and 0xff
            val blue = rgba[pixel + 2].toInt() and 0xff
            destination[index++] = ((77 * red + 150 * green + 29 * blue + 128) shr 8).toByte()
        }
    }
}

/** Diff decisions are compared to the last successfully emitted frame. Times must be monotonic. */
internal class ScreenFrameDiffGate(
    private val threshold: Float = 4.0f / 255f,
    private val maxSkipIntervalMs: Long = 8_000,
) {
    private val lastEmitted = ByteArray(SCREEN_THUMBNAIL_BYTES)
    private var lastEmittedAtMs: Long? = null

    init {
        require(threshold in 0f..1f && maxSkipIntervalMs > 0)
    }

    fun shouldEmit(thumbnail: ByteArray, nowMs: Long, forceFresh: Boolean = false): Boolean {
        require(thumbnail.size == SCREEN_THUMBNAIL_BYTES)
        val lastTime = lastEmittedAtMs ?: return true
        if (forceFresh || nowMs - lastTime >= maxSkipIntervalMs) return true
        var difference = 0
        for (index in thumbnail.indices) {
            val previous = lastEmitted[index].toInt() and 0xff
            val current = thumbnail[index].toInt() and 0xff
            difference += abs(current - previous)
        }
        return difference / (SCREEN_THUMBNAIL_BYTES * 255f) >= threshold
    }

    fun markEmitted(thumbnail: ByteArray, nowMs: Long) {
        require(thumbnail.size == SCREEN_THUMBNAIL_BYTES)
        thumbnail.copyInto(lastEmitted)
        lastEmittedAtMs = nowMs
    }

    fun reset() {
        lastEmittedAtMs = null
    }
}
