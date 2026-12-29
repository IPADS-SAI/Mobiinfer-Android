package com.mobiinfer.demo

import android.annotation.SuppressLint
import android.graphics.Bitmap
import android.graphics.Matrix
import android.graphics.SurfaceTexture
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.hardware.display.DisplayManager
import android.net.Uri
import android.os.Handler
import android.os.HandlerThread
import android.os.Looper
import android.util.Log
import android.util.Size
import android.view.Surface
import android.view.TextureView
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.FileProvider
import androidx.core.view.isVisible
import androidx.lifecycle.lifecycleScope
import com.google.android.material.bottomsheet.BottomSheetBehavior
import com.google.android.material.bottomsheet.BottomSheetDialog
import com.mobiinfer.demo.databinding.SheetLiveCameraBinding
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import kotlin.math.roundToInt

internal class LiveCameraSheetController(
    private val activity: AppCompatActivity,
    private val onPhoto: (Uri) -> Unit,
    private val onBurst: (List<Bitmap>) -> Unit,
    private val onStartVideoCall: (preferFrontCamera: Boolean) -> Unit = {},
) {
    private var sheet: CameraSheet? = null

    fun show(videoSupported: Boolean, duplexVideoCallSupported: Boolean = false) {
        if (sheet != null) return
        val current = CameraSheet(videoSupported, duplexVideoCallSupported)
        sheet = current
        current.show()
    }

    fun dismiss() {
        sheet?.close()
    }

    private inner class CameraSheet(
        videoSupported: Boolean,
        duplexVideoCallSupported: Boolean,
    ) :
        TextureView.SurfaceTextureListener, DisplayManager.DisplayListener {
        private val cameraManager = activity.getSystemService(CameraManager::class.java)
        private val displayManager = activity.getSystemService(DisplayManager::class.java)
        private val binding = SheetLiveCameraBinding.inflate(activity.layoutInflater)
        private val preview = binding.liveCameraPreview
        private val dialog = BottomSheetDialog(activity)
        private val mainHandler = Handler(Looper.getMainLooper())
        private val worker = HandlerThread("chat-camera").apply { start() }
        private val cameraHandler = Handler(worker.looper)
        private var camera: CameraDevice? = null
        private var session: CameraCaptureSession? = null
        private var surface: Surface? = null
        private var previewSize: Size? = null
        private var sensorOrientation = 0
        private var transformRotation = -1
        private var generation = 0
        private var frontId: String? = null
        private var backId: String? = null
        private var cameraId: String? = null
        private var captureJob: Job? = null
        private var previewReady = false
        private var capturing = false
        private var closed = false

        init {
            binding.liveCameraVideoCall.isVisible = duplexVideoCallSupported
            binding.liveCameraVideoCall.setOnClickListener {
                val preferFront = frontId != null && cameraId == frontId
                close()
                mainHandler.post { onStartVideoCall(preferFront) }
            }
            binding.liveCameraBurst.isVisible = videoSupported
            binding.liveCameraFlip.isEnabled = false
            binding.liveCameraFlip.setOnClickListener {
                cameraId = if (cameraId == frontId) backId else frontId
                preview.surfaceTexture?.let(::openCamera)
            }
            binding.liveCameraPhoto.setOnClickListener { capturePhoto() }
            binding.liveCameraBurst.setOnClickListener { captureBurst() }
            preview.surfaceTextureListener = this
            dialog.setContentView(binding.root)
            dialog.setOnDismissListener { release() }
        }

        fun show() {
            try {
                val ids = cameraManager.cameraIdList
                for (id in ids) {
                    when (cameraManager.getCameraCharacteristics(id).get(CameraCharacteristics.LENS_FACING)) {
                        CameraCharacteristics.LENS_FACING_FRONT -> if (frontId == null) frontId = id
                        CameraCharacteristics.LENS_FACING_BACK -> if (backId == null) backId = id
                    }
                }
                cameraId = backId ?: frontId ?: ids.firstOrNull()
            } catch (e: Exception) {
                Log.w(TAG, "Unable to list cameras", e)
            }
            binding.liveCameraFlip.isVisible = frontId != null && backId != null
            if (cameraId == null) showStatus(R.string.live_camera_unavailable)
            displayManager.registerDisplayListener(this, mainHandler)
            dialog.behavior.state = BottomSheetBehavior.STATE_EXPANDED
            dialog.show()
        }

        fun close() {
            release()
            dialog.dismiss()
        }

        private fun release() {
            if (closed) return
            closed = true
            closePreview()
            preview.surfaceTextureListener = null
            displayManager.unregisterDisplayListener(this)
            worker.quitSafely()
            if (sheet === this) sheet = null
        }

        private fun closePreview() {
            generation++
            previewReady = false
            captureJob?.cancel()
            session?.close()
            session = null
            camera?.close()
            camera = null
            surface?.release()
            surface = null
            updateButtons()
        }

        override fun onSurfaceTextureAvailable(texture: SurfaceTexture, width: Int, height: Int) {
            openCamera(texture)
        }

        override fun onSurfaceTextureSizeChanged(texture: SurfaceTexture, width: Int, height: Int) {
            updateTransform()
        }

        override fun onSurfaceTextureDestroyed(texture: SurfaceTexture): Boolean {
            closePreview()
            return true
        }

        override fun onSurfaceTextureUpdated(texture: SurfaceTexture) {
            if (!previewReady && session != null) {
                previewReady = true
                if (!capturing) showStatus(null)
                updateButtons()
            }
        }

        override fun onDisplayAdded(displayId: Int) = Unit
        override fun onDisplayRemoved(displayId: Int) = Unit
        override fun onDisplayChanged(displayId: Int) {
            if (preview.display?.displayId == displayId && preview.display?.rotation != transformRotation) {
                updateTransform()
            }
        }

        // MainActivity opens this sheet only after the runtime permission is granted.
        @SuppressLint("MissingPermission")
        private fun openCamera(texture: SurfaceTexture) {
            val id = cameraId ?: return
            if (closed) return
            closePreview()
            val opening = generation
            showStatus(R.string.live_camera_opening)
            try {
                val characteristics = cameraManager.getCameraCharacteristics(id)
                sensorOrientation = characteristics.get(CameraCharacteristics.SENSOR_ORIENTATION) ?: 0
                val sizes = checkNotNull(characteristics.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP))
                    .getOutputSizes(SurfaceTexture::class.java)
                val size = sizes.filter { it.width.toLong() * it.height <= MAX_PREVIEW_PIXELS }
                    .maxByOrNull { it.width.toLong() * it.height }
                    ?: sizes.minBy { it.width.toLong() * it.height }
                previewSize = size
                updateTransform()
                texture.setDefaultBufferSize(size.width, size.height)
                val target = Surface(texture).also { surface = it }
                // Keep the device/session callbacks on the main looper so a late onOpened
                // can close its device even after the capture worker has shut down.
                cameraManager.openCamera(id, object : CameraDevice.StateCallback() {
                    override fun onOpened(device: CameraDevice) {
                        if (opening != generation) {
                            device.close()
                            return
                        }
                        camera = device
                        startPreview(device, target, opening)
                    }

                    override fun onDisconnected(device: CameraDevice) {
                        device.close()
                        if (opening == generation) failPreview()
                    }

                    override fun onError(device: CameraDevice, error: Int) {
                        device.close()
                        if (opening == generation) failPreview()
                    }
                }, mainHandler)
            } catch (e: Exception) {
                failPreview(e)
            }
        }

        @Suppress("DEPRECATION")
        private fun startPreview(device: CameraDevice, target: Surface, opening: Int) {
            try {
                device.createCaptureSession(listOf(target), object : CameraCaptureSession.StateCallback() {
                    override fun onConfigured(configured: CameraCaptureSession) {
                        if (opening != generation) {
                            configured.close()
                            return
                        }
                        session = configured
                        cameraHandler.post {
                            try {
                                val request = device.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW)
                                    .apply { addTarget(target) }
                                    .build()
                                configured.setRepeatingRequest(request, null, cameraHandler)
                            } catch (e: Exception) {
                                mainHandler.post { if (opening == generation) failPreview(e) }
                            }
                        }
                    }

                    override fun onConfigureFailed(configured: CameraCaptureSession) {
                        configured.close()
                        if (opening == generation) failPreview()
                    }
                }, mainHandler)
            } catch (e: Exception) {
                failPreview(e)
            }
        }

        private fun updateTransform() {
            val size = previewSize ?: return
            val width = preview.width.toFloat()
            val height = preview.height.toFloat()
            if (width <= 0f || height <= 0f) return
            val rotation = preview.display?.rotation ?: Surface.ROTATION_0
            transformRotation = rotation
            val sensorSwapsAxes = sensorOrientation % 180 != 0
            val displaySwapsAxes = rotation == Surface.ROTATION_90 || rotation == Surface.ROTATION_270
            // TextureView applies the sensor rotation. Undo its stretch, then rotate
            // for the display and uniformly center-crop to the viewfinder bounds.
            val bufferWidth = if (sensorSwapsAxes) size.height else size.width
            val bufferHeight = if (sensorSwapsAxes) size.width else size.height
            val displayWidth = if (displaySwapsAxes) bufferHeight else bufferWidth
            val displayHeight = if (displaySwapsAxes) bufferWidth else bufferHeight
            val scale = maxOf(width / displayWidth, height / displayHeight)
            val cx = width / 2
            val cy = height / 2
            preview.setTransform(Matrix().apply {
                setScale(bufferWidth * scale / width, bufferHeight * scale / height, cx, cy)
                postRotate(-90f * rotation, cx, cy)
            })
        }

        private fun capturePhoto() = capture {
            val bitmap = readFrame()
            val file = try {
                withContext(Dispatchers.IO) {
                    val directory = File(activity.cacheDir, "chat_camera")
                    check(directory.mkdirs() || directory.isDirectory)
                    val jpeg = File.createTempFile("photo-", ".jpg", directory)
                    try {
                        jpeg.outputStream().use { output ->
                            check(bitmap.compress(Bitmap.CompressFormat.JPEG, MediaAttachmentHelper.JPEG_REENCODE_QUALITY, output))
                        }
                        jpeg
                    } catch (e: Exception) {
                        jpeg.delete()
                        throw e
                    }
                }
            } finally {
                bitmap.recycle()
            }
            val uri = FileProvider.getUriForFile(activity, "${activity.packageName}.fileprovider", file)
            close()
            onPhoto(uri)
        }

        private fun captureBurst() = capture {
            val frames = ArrayList<Bitmap>(BURST_FRAMES)
            var handedOff = false
            try {
                repeat(BURST_FRAMES) { index ->
                    showStatus(R.string.live_camera_capturing, index + 1, BURST_FRAMES)
                    delay(VideoFrameExtractor.LIVE_CAPTURE_INTERVAL_MS)
                    frames.add(readFrame())
                }
                close()
                onBurst(frames)
                handedOff = true
            } finally {
                if (!handedOff) frames.forEach { it.recycle() }
            }
        }

        private fun capture(block: suspend () -> Unit) {
            if (!previewReady || capturing || closed) return
            capturing = true
            updateButtons()
            captureJob = activity.lifecycleScope.launch {
                try {
                    block()
                } catch (e: CancellationException) {
                    throw e
                } catch (e: Exception) {
                    Log.w(TAG, "Camera capture failed", e)
                    showStatus(R.string.live_camera_error)
                } finally {
                    capturing = false
                    updateButtons()
                }
            }
        }

        private fun readFrame(): Bitmap {
            check(previewReady && preview.width > 0 && preview.height > 0)
            val scale = minOf(1f, MAX_FRAME_EDGE.toFloat() / maxOf(preview.width, preview.height))
            val width = (preview.width * scale).roundToInt().coerceAtLeast(1)
            val height = (preview.height * scale).roundToInt().coerceAtLeast(1)
            return checkNotNull(preview.getBitmap(width, height))
        }

        private fun failPreview(error: Exception? = null) {
            if (error != null) Log.w(TAG, "Camera preview failed", error)
            closePreview()
            showStatus(R.string.live_camera_error)
        }

        private fun updateButtons() {
            binding.liveCameraPhoto.isEnabled = previewReady && !capturing
            binding.liveCameraBurst.isEnabled = previewReady && !capturing
            binding.liveCameraFlip.isEnabled = !closed && !capturing && (previewReady || surface == null)
        }

        private fun showStatus(message: Int?, vararg args: Any) {
            binding.liveCameraStatus.isVisible = message != null
            if (message != null) binding.liveCameraStatus.text = activity.getString(message, *args)
        }
    }

    private companion object {
        const val TAG = "LiveCameraSheet"
        const val BURST_FRAMES = 6
        const val MAX_FRAME_EDGE = 960
        const val MAX_PREVIEW_PIXELS = 1280L * 720
    }
}
