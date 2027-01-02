package com.mobiinfer.demo

import android.content.Context
import android.net.Uri
import android.util.Log
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.withContext

/**
 * Coordinates image and video frame prefill, live vision token-limit syncing,
 * and bounded content-URI byte reading for [LlamaEngine].
 */
internal class LlamaVisionPrefillCoordinator(
    private val context: Context,
    private val llamaDispatcher: CoroutineDispatcher,
    private val serverFirstBridge: ServerFirstChatBridge,
    private val pendingNativeImages: MutableList<ByteArray>,
    private val localApiCoordinator: LlamaLocalApiCoordinator,
    private val isNativeLoaded: () -> Boolean,
    private val isNativeCallTimedOut: () -> Boolean,
    private val isMmprojLoaded: () -> Boolean,
    private val isVideoSupported: () -> Boolean,
    private val minicpmvVersion: () -> Int,
    private val currentState: () -> LlamaState,
    private val setState: (LlamaState) -> Unit,
    private val isLoadedModelMoe: () -> Boolean,
    private val isLoadedDenseUsingEmbeddedServer: () -> Boolean,
    private val isLoadedHexagonNpu: () -> Boolean,
    private val isLowVmemDevice: () -> Boolean,
    private val resolveActiveModel: () -> ModelInfo,
    private val isServerFirstEnabled: () -> Boolean,
    private val isDenseServerFirstEnabled: () -> Boolean,
    private val hasBenchmarkRuntimeOverride: () -> Boolean,
    private val isVisionLoadedOnServer: () -> Boolean,
    private val hasDeferredVisionOnServer: () -> Boolean,
    private val hasPendingNativeVideoPrefill: () -> Boolean,
    private val setPendingNativeVideoPrefill: (Boolean) -> Unit,
    private val isNativeHistorySyncedWithBridge: () -> Boolean,
    private val syncBridgeHistoryToNativeLocked: () -> Unit,
    private val setImageTokenLimitsNative: (Int, Int) -> Unit,
    private val setImageMaxSliceNumsNative: (Int) -> Unit,
    private val setDeferredVideoSliceRestore: (Int?) -> Unit = {},
    private val prefillImageNative: (ByteArray, Int) -> Int,
    private val prefillImageRgbNative: (ByteArray, Int, Int) -> Int,
    private val nativeErrorSuffix: () -> String,
    private val consumePendingPressure: suspend () -> Unit,
) {
    @Volatile
    private var appliedImageMinTokens: Int = Int.MIN_VALUE

    @Volatile
    private var appliedImageMaxTokens: Int = Int.MIN_VALUE

    companion object {
        private const val TAG = "LlamaEngine"

        internal fun canUseDirectRgbPrefill(
            skipNativePrefill: Boolean,
            loadedModelIsMoe: Boolean,
            loadedDenseUsingEmbeddedServer: Boolean,
            rawRgbBytes: ByteArray?,
            rawRgbWidth: Int,
            rawRgbHeight: Int,
        ): Boolean =
            !skipNativePrefill &&
                !loadedModelIsMoe &&
                !loadedDenseUsingEmbeddedServer &&
                rawRgbBytes != null &&
                rawRgbWidth > 0 &&
                rawRgbHeight > 0 &&
                rawRgbBytes.size.toLong() == rawRgbWidth.toLong() * rawRgbHeight.toLong() * 3L
    }

    fun recordAppliedTokenLimits(minTokens: Int, maxTokens: Int) {
        appliedImageMinTokens = minTokens
        appliedImageMaxTokens = maxTokens
    }

    fun resetAppliedTokenLimits() {
        appliedImageMinTokens = Int.MIN_VALUE
        appliedImageMaxTokens = Int.MIN_VALUE
    }

    fun applyVisionTokenLimitsLocked(preset: VisionResolutionPreset) {
        if (!isNativeLoaded() || isNativeCallTimedOut()) return
        val model = resolveActiveModel()
        val (desiredMin, desiredMax) = VisionResolutionPreset.resolveTokenLimits(
            model = model,
            preset = preset,
            lowVmem = isLowVmemDevice(),
        )
        if (appliedImageMinTokens == desiredMin && appliedImageMaxTokens == desiredMax) {
            return
        }
        setImageTokenLimitsNative(desiredMin, desiredMax)
        appliedImageMinTokens = desiredMin
        appliedImageMaxTokens = desiredMax
        Log.i(TAG, "Vision resolution applied live: preset=$preset tokens=$desiredMin..$desiredMax")
        RuntimeLogBuffer.log("vision", "Resolution preset=$preset (tokens=$desiredMin..$desiredMax)")
    }

    suspend fun syncVisionTokenLimitsIfNeeded() {
        if (!isNativeLoaded() || isNativeCallTimedOut()) return
        val preset = LlamaEngine.getVisionResolutionPreset(context)
        val model = resolveActiveModel()
        val (desiredMin, desiredMax) = VisionResolutionPreset.resolveTokenLimits(
            model = model,
            preset = preset,
            lowVmem = isLowVmemDevice(),
        )
        if (appliedImageMinTokens == desiredMin && appliedImageMaxTokens == desiredMax) {
            return
        }
        withContext(llamaDispatcher) {
            applyVisionTokenLimitsLocked(preset)
        }
    }

    suspend fun prefillImageOnDispatcher(
        imageData: ByteArray,
        rawRgbBytes: ByteArray?,
        rawRgbWidth: Int,
        rawRgbHeight: Int,
    ) = withContext(llamaDispatcher) {
        check(isMmprojLoaded()) { "Vision model not loaded!" }
        val state = currentState()
        check(state is LlamaState.ModelReady) {
            "Cannot prefill image in ${state.javaClass.simpleName}!"
        }

        val loadedMoe = isLoadedModelMoe()
        val denseEmbedded = isLoadedDenseUsingEmbeddedServer()
        val skipNativePrefill = ServerFirstChatBridge.shouldUseServerFirst(
            flagEnabled = isServerFirstEnabled(),
            isHexagonNpuMoe = loadedMoe && isLoadedHexagonNpu(),
            loopbackPort = localApiCoordinator.internalLoopbackPort,
            internalToken = localApiCoordinator.internalLoopbackToken,
            hasBenchmarkRuntimeOverride = hasBenchmarkRuntimeOverride(),
            hasPendingOrHistoryImages = true,
            visionLoadedOnServer = isVisionLoadedOnServer(),
            hasDeferredVisionOnServer = hasDeferredVisionOnServer(),
            hasPendingVideoPrefill = hasPendingNativeVideoPrefill(),
            denseServerFirstEnabled = isDenseServerFirstEnabled() || denseEmbedded,
            isDenseUsingEmbeddedServer = denseEmbedded,
        )
        val useDirectRgb = canUseDirectRgbPrefill(
            skipNativePrefill = skipNativePrefill,
            loadedModelIsMoe = loadedMoe,
            loadedDenseUsingEmbeddedServer = denseEmbedded,
            rawRgbBytes = rawRgbBytes,
            rawRgbWidth = rawRgbWidth,
            rawRgbHeight = rawRgbHeight,
        )

        if (!useDirectRgb) {
            require(imageData.isNotEmpty()) { "Encoded image bytes required for non-direct prefill path" }
        }

        Log.i(TAG, "Prefilling image...")
        setState(LlamaState.PrefillingImage)

        if (useDirectRgb) {
            val result = prefillImageRgbNative(rawRgbBytes!!, rawRgbWidth, rawRgbHeight)
            if (result != 0) {
                serverFirstBridge.clearPendingImages()
                pendingNativeImages.clear()
                setState(LlamaState.ModelReady)
                throw RuntimeException("Failed to prefill RGB image (code: $result)${nativeErrorSuffix()}")
            }
        } else {
            serverFirstBridge.addPendingImage(imageData)
            if (!skipNativePrefill) {
                if (loadedMoe || denseEmbedded) {
                    pendingNativeImages.add(imageData)
                }
                val result = prefillImageNative(imageData, imageData.size)
                if (result != 0) {
                    serverFirstBridge.clearPendingImages()
                    pendingNativeImages.clear()
                    setState(LlamaState.ModelReady)
                    throw RuntimeException("Failed to prefill image (code: $result)${nativeErrorSuffix()}")
                }
            }
        }
        Log.i(TAG, "Image prefilled!")
        setState(LlamaState.ModelReady)
        consumePendingPressure()
    }

    suspend fun prefillVideoFramesOnDispatcher(
        frames: List<ByteArray>,
        directRgbAllowed: Boolean,
        onProgress: suspend (current: Int, total: Int) -> Unit,
    ) = withContext(llamaDispatcher) {
        check(isMmprojLoaded()) { "Vision model not loaded!" }
        check(isVideoSupported()) {
            "Video understanding unavailable for vision model version ${minicpmvVersion()}"
        }
        val state = currentState()
        check(state is LlamaState.ModelReady) {
            "Cannot prefill video in ${state.javaClass.simpleName}!"
        }
        require(frames.isNotEmpty()) { "No frames to prefill" }

        val savedSliceCap = LlamaEngine.getImageMaxSliceNums(context)
        val needSliceOverride = savedSliceCap > 1
        val usesDeferredServerSubmit = isLoadedModelMoe() || isLoadedDenseUsingEmbeddedServer()
        var videoPrefillSucceeded = false

        Log.i(TAG, "Prefilling ${frames.size} video frames (savedSlice=$savedSliceCap, override=$needSliceOverride)")
        setState(LlamaState.PrefillingImage)
        try {
            if (usesDeferredServerSubmit &&
                !isNativeHistorySyncedWithBridge() &&
                serverFirstBridge.hasCommittedTurns()
            ) {
                syncBridgeHistoryToNativeLocked()
            }
            if (needSliceOverride) {
                Log.i(TAG, "Temporarily forcing image_max_slice_nums=1 for video frames")
                setImageMaxSliceNumsNative(1)
            }
            VideoFrameHistory.prefillAndPublish(
                frames = frames,
                retainForHistory = usesDeferredServerSubmit,
                prepareFrame = VideoFrameHistory::prepareJpeg,
                onProgress = onProgress,
                publishFrame = { serverFirstBridge.addPendingImage(it) },
                prefillFrame = { idx, frame ->
                    val rawRgb = VideoFrameExtractor.decodeRawRgbFrame(frame)
                    var encodedFrame = frame
                    val rc = if (rawRgb != null) {
                        if (directRgbAllowed) {
                            prefillImageRgbNative(rawRgb.rgbBytes, rawRgb.width, rawRgb.height)
                        } else {
                            val jpegBytes = VideoFrameExtractor.encodeRawRgbToJpeg(rawRgb)
                            encodedFrame = jpegBytes
                            prefillImageNative(jpegBytes, jpegBytes.size)
                        }
                    } else {
                        prefillImageNative(frame, frame.size)
                    }
                    if (rc != 0) {
                        throw RuntimeException(
                            "Failed to prefill video frame ${idx + 1}/${frames.size} (code: $rc)"
                        )
                    }
                    encodedFrame
                },
            )
            setPendingNativeVideoPrefill(true)
            videoPrefillSucceeded = true
            if (needSliceOverride && usesDeferredServerSubmit) {
                setDeferredVideoSliceRestore(savedSliceCap)
            }
            Log.i(TAG, "Video frames prefilled successfully")
        } finally {
            if (needSliceOverride && (!usesDeferredServerSubmit || !videoPrefillSucceeded)) {
                Log.i(TAG, "Restoring image_max_slice_nums=$savedSliceCap after video")
                setImageMaxSliceNumsNative(savedSliceCap)
            }
            setState(LlamaState.ModelReady)
            runCatchingNonCancellation { consumePendingPressure() }
            try {
                localApiCoordinator.consumePendingSilentLoopbackDowngradeLocked()
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                Log.w(TAG, "Deferred silent loopback downgrade after video prefill failed", e)
            }
        }
    }

    fun readUriBytes(uriString: String): ByteArray? = try {
        context.contentResolver.openInputStream(Uri.parse(uriString))?.use { stream ->
            LlamaEngine.readBoundedStreamBytes(stream, LlamaEngine.MAX_URI_READ_BYTES).also { bytes ->
                if (bytes == null) {
                    Log.w(
                        TAG,
                        "Image URI exceeds ${LlamaEngine.MAX_URI_READ_BYTES / (1024 * 1024)} MiB limit, skipping: $uriString"
                    )
                }
            }
        }
    } catch (e: CancellationException) {
        throw e
    } catch (e: Exception) {
        Log.w(TAG, "Failed to read image URI: $uriString", e)
        null
    }
}
