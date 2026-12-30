package com.mobiinfer.demo

import android.accessibilityservice.AccessibilityService
import android.accessibilityservice.GestureDescription
import android.content.Context
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.Path
import android.graphics.Rect
import android.text.InputType
import android.os.Build
import android.view.Display
import android.view.accessibility.AccessibilityEvent
import android.view.accessibility.AccessibilityNodeInfo
import androidx.annotation.RequiresApi

enum class OmniAccessibilityStatus {
    OPT_IN_REQUIRED,
    SERVICE_NOT_CONNECTED,
    GESTURE_OPT_IN_REQUIRED,
    NO_ACTIVE_WINDOW,
    UNSUPPORTED,
    INVALID_GESTURE,
    GESTURE_SUBMITTED,
    FAILED,
}

sealed interface ScreenReadResult {
    data class Success(val text: String) : ScreenReadResult
    data class Unavailable(val status: OmniAccessibilityStatus) : ScreenReadResult
}

sealed interface ScreenBitmapResult {
    /** The caller owns this bitmap. It may contain sensitive pixels visible on the display. */
    data class Success(val bitmap: Bitmap) : ScreenBitmapResult
    data class Unavailable(
        val status: OmniAccessibilityStatus,
        val platformErrorCode: Int? = null,
    ) : ScreenBitmapResult
}

class OmniAccessibilityService : AccessibilityService() {

    override fun onServiceConnected() {
        super.onServiceConnected()
        instance = this
    }

    override fun onUnbind(intent: Intent?): Boolean {
        disconnect()
        return super.onUnbind(intent)
    }

    override fun onDestroy() {
        disconnect()
        super.onDestroy()
    }

    override fun onAccessibilityEvent(event: AccessibilityEvent?) = Unit

    override fun onInterrupt() = Unit

    private fun disconnect() {
        if (instance === this) instance = null
    }

    private fun readScreen(maxNodes: Int, maxDepth: Int, maxChars: Int): ScreenReadResult {
        accessBlock(this, this)?.let { return ScreenReadResult.Unavailable(it) }
        return readScreenWithConsent({ accessBlock(this, this) }) {
            val root = rootInActiveWindow
            if (root == null) ScreenReadResult.Unavailable(OmniAccessibilityStatus.NO_ACTIVE_WINDOW)
            else ScreenReadResult.Success(
                AccessibilityTreeFormatter.format(AndroidTreeNode(root), maxNodes, maxDepth, maxChars),
            )
        }
    }

    @RequiresApi(Build.VERSION_CODES.R)
    private fun takeDisplayBitmap(callback: (ScreenBitmapResult) -> Unit) {
        accessBlock(this, this)?.let {
            callback(ScreenBitmapResult.Unavailable(it))
            return
        }
        val screenshotCallback = object : TakeScreenshotCallback {
            override fun onSuccess(screenshot: ScreenshotResult) {
                val buffer = screenshot.hardwareBuffer
                var bitmap: Bitmap? = null
                try {
                    if (accessBlock(this@OmniAccessibilityService, this@OmniAccessibilityService) == null) {
                        val hardwareBitmap = Bitmap.wrapHardwareBuffer(buffer, screenshot.colorSpace)
                        try {
                            bitmap = hardwareBitmap?.copy(Bitmap.Config.ARGB_8888, false)
                        } finally {
                            hardwareBitmap?.recycle()
                        }
                    }
                } catch (_: IllegalArgumentException) {
                    // The platform can return a buffer that Bitmap cannot wrap.
                } finally {
                    buffer.close()
                }

                val blocked = accessBlock(this@OmniAccessibilityService, this@OmniAccessibilityService)
                val captured = bitmap
                if (blocked == null && captured != null) {
                    callback(ScreenBitmapResult.Success(captured))
                } else {
                    captured?.recycle()
                    callback(ScreenBitmapResult.Unavailable(blocked ?: OmniAccessibilityStatus.FAILED))
                }
            }

            override fun onFailure(errorCode: Int) {
                val blocked = accessBlock(this@OmniAccessibilityService, this@OmniAccessibilityService)
                callback(
                    if (blocked == null) ScreenBitmapResult.Unavailable(OmniAccessibilityStatus.FAILED, errorCode)
                    else ScreenBitmapResult.Unavailable(blocked),
                )
            }
        }
        try {
            takeScreenshot(Display.DEFAULT_DISPLAY, mainExecutor, screenshotCallback)
        } catch (_: SecurityException) {
            callback(ScreenBitmapResult.Unavailable(OmniAccessibilityStatus.FAILED))
        }
    }

    private fun sendGesture(
        startX: Float, startY: Float, endX: Float, endY: Float, durationMs: Long,
    ): OmniAccessibilityStatus {
        if (listOf(startX, startY, endX, endY).any { !it.isFinite() || it < 0f } ||
            durationMs !in 1L..GestureDescription.getMaxGestureDuration()
        ) {
            return OmniAccessibilityStatus.INVALID_GESTURE
        }
        val path = Path().apply {
            moveTo(startX, startY)
            if (startX != endX || startY != endY) lineTo(endX, endY)
        }
        val gesture = GestureDescription.Builder()
            .addStroke(GestureDescription.StrokeDescription(path, 0, durationMs))
            .build()
        accessBlock(this, this, gesture = true)?.let { return it }
        return if (dispatchGesture(gesture, null, null)) OmniAccessibilityStatus.GESTURE_SUBMITTED
        else OmniAccessibilityStatus.FAILED
    }

    companion object {
        private const val PREFERENCES = "omni_accessibility"
        private const val READER_KEY = "accessibility_screen_reader_enabled"
        private const val GESTURE_KEY = "accessibility_gesture_control_enabled"

        @Volatile
        private var instance: OmniAccessibilityService? = null

        private fun preferences(context: Context) =
            context.getSharedPreferences(PREFERENCES, Context.MODE_PRIVATE)

        fun isOptInEnabled(context: Context): Boolean = readerOptIn(preferences(context)::getBoolean)

        fun setOptInEnabled(context: Context, enabled: Boolean) {
            preferences(context).edit().putBoolean(READER_KEY, enabled).apply()
        }

        fun isGestureOptInEnabled(context: Context): Boolean = gestureOptIn(preferences(context)::getBoolean)

        fun setGestureOptInEnabled(context: Context, enabled: Boolean) {
            preferences(context).edit().putBoolean(GESTURE_KEY, enabled).apply()
        }

        internal fun readerOptIn(getBoolean: (String, Boolean) -> Boolean): Boolean = getBoolean(READER_KEY, false)

        internal fun gestureOptIn(getBoolean: (String, Boolean) -> Boolean): Boolean = getBoolean(GESTURE_KEY, false)

        internal fun accessStatus(
            optedIn: Boolean,
            connected: Boolean,
            gestureOptedIn: Boolean = true,
        ): OmniAccessibilityStatus? = when {
            !optedIn -> OmniAccessibilityStatus.OPT_IN_REQUIRED
            !connected -> OmniAccessibilityStatus.SERVICE_NOT_CONNECTED
            !gestureOptedIn -> OmniAccessibilityStatus.GESTURE_OPT_IN_REQUIRED
            else -> null
        }

        private fun accessBlock(
            context: Context,
            service: OmniAccessibilityService?,
            gesture: Boolean = false,
        ): OmniAccessibilityStatus? = accessStatus(
            optedIn = isOptInEnabled(context),
            connected = service != null && instance === service,
            gestureOptedIn = !gesture || isGestureOptInEnabled(context),
        )

        fun captureStructuredScreenText(
            context: Context,
            maxNodes: Int = 120,
            maxDepth: Int = 12,
            maxChars: Int = 3000,
        ): ScreenReadResult {
            val service = instance
            accessBlock(context, service)?.let { return ScreenReadResult.Unavailable(it) }
            return checkNotNull(service).readScreen(maxNodes, maxDepth, maxChars)
        }

        /** Requests a full-display screenshot. Call only for an explicit screenshot request. */
        fun captureScreenBitmapAsync(context: Context, callback: (ScreenBitmapResult) -> Unit) {
            val service = instance
            val blocked = accessBlock(context, service)
            when {
                blocked != null -> callback(ScreenBitmapResult.Unavailable(blocked))
                Build.VERSION.SDK_INT < Build.VERSION_CODES.R ->
                    callback(ScreenBitmapResult.Unavailable(OmniAccessibilityStatus.UNSUPPORTED))
                else -> checkNotNull(service).takeDisplayBitmap(callback)
            }
        }

        /** Coordinates are in display pixels. Submission does not imply gesture completion. */
        fun performTap(context: Context, x: Float, y: Float): OmniAccessibilityStatus =
            submitGesture(context, x, y, x, y, durationMs = 50)

        fun performScroll(
            context: Context,
            startX: Float,
            startY: Float,
            endX: Float,
            endY: Float,
            durationMs: Long = 300,
        ): OmniAccessibilityStatus = submitGesture(context, startX, startY, endX, endY, durationMs)

        private fun submitGesture(
            context: Context,
            startX: Float,
            startY: Float,
            endX: Float,
            endY: Float,
            durationMs: Long,
        ): OmniAccessibilityStatus {
            val service = instance
            accessBlock(context, service, gesture = true)?.let { return it }
            return checkNotNull(service).sendGesture(startX, startY, endX, endY, durationMs)
        }
    }
}

internal fun readScreenWithConsent(
    accessBlock: () -> OmniAccessibilityStatus?,
    read: () -> ScreenReadResult,
): ScreenReadResult {
    accessBlock()?.let { return ScreenReadResult.Unavailable(it) }
    val result = read()
    return accessBlock()?.let { ScreenReadResult.Unavailable(it) } ?: result
}

private val sensitiveFieldTokens = listOf(
    "otp", "onetimecode", "creditcard", "cvv", "cvc", "passcode", "password",
    "cardnumber", "smscode", "secret", "token", "authcode",
)
private val pinFieldToken = Regex("""(?i)(?:^|[^a-z0-9])pin(?:[0-9]+)?(?:$|[^a-z0-9])""")
private val camelCaseBoundary = Regex("""(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])""")

internal fun isSensitiveAccessibilityInput(inputType: Int, autofillHints: List<String>): Boolean {
    val variation = inputType and InputType.TYPE_MASK_VARIATION
    val password = when (inputType and InputType.TYPE_MASK_CLASS) {
        InputType.TYPE_CLASS_TEXT -> variation == InputType.TYPE_TEXT_VARIATION_PASSWORD ||
            variation == InputType.TYPE_TEXT_VARIATION_VISIBLE_PASSWORD ||
            variation == InputType.TYPE_TEXT_VARIATION_WEB_PASSWORD
        InputType.TYPE_CLASS_NUMBER -> variation == InputType.TYPE_NUMBER_VARIATION_PASSWORD
        else -> false
    }
    return password || autofillHints.any {
        val hint = it.lowercase(java.util.Locale.ROOT).filter(Char::isLetterOrDigit)
        sensitiveFieldTokens.any(hint::contains) ||
            pinFieldToken.containsMatchIn(camelCaseBoundary.replace(it, " "))
    }
}

private class AndroidTreeNode(private val node: AccessibilityNodeInfo) : AccessibilityTreeFormatter.Node {
    override val isPassword: Boolean
        get() {
            if (node.isPassword || isSensitiveAccessibilityInput(node.inputType, emptyList())) return true
            if (Build.VERSION.SDK_INT >= 34 && node.isAccessibilityDataSensitive) return true
            // AccessibilityNodeInfo has no autofillHints getter. Inspect metadata exposed by the view.
            val extras = node.extras
            val hints = extras.keySet().filter { it.contains("autofill", ignoreCase = true) }
                .flatMap { key ->
                    extras.getCharSequenceArray(key)?.map(CharSequence::toString)
                        ?: extras.getStringArrayList(key)
                        ?: listOfNotNull(extras.getCharSequence(key)?.toString())
                }
            val labelHints = if (node.isEditable) {
                listOfNotNull(node.viewIdResourceName?.substringAfterLast('/'),
                    if (Build.VERSION.SDK_INT >= 26) node.hintText?.toString() else null)
            } else emptyList()
            return isSensitiveAccessibilityInput(node.inputType, hints + labelHints)
        }
    override val isVisible get() = node.isVisibleToUser
    override val packageName get() = node.packageName
    override val childCount get() = node.childCount
    override val bounds: AccessibilityTreeFormatter.Bounds
        get() {
            val rect = Rect()
            node.getBoundsInScreen(rect)
            return AccessibilityTreeFormatter.Bounds(rect.left, rect.top, rect.right, rect.bottom)
        }

    override fun content() = AccessibilityTreeFormatter.Content(
        node.text, node.contentDescription, node.isClickable, node.isEditable,
    )

    override fun childAt(index: Int) = node.getChild(index)?.let(::AndroidTreeNode)

    @Suppress("DEPRECATION")
    override fun close() {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.TIRAMISU) node.recycle()
    }
}

internal object AccessibilityTreeFormatter {
    interface Node : AutoCloseable {
        val isPassword: Boolean
        val isVisible: Boolean
        val packageName: CharSequence?
        val bounds: Bounds
        val childCount: Int
        fun content(): Content
        fun childAt(index: Int): Node?
    }

    data class Content(
        val text: CharSequence?,
        val description: CharSequence? = null,
        val clickable: Boolean = false,
        val editable: Boolean = false,
    )

    data class Bounds(val left: Int, val top: Int, val right: Int, val bottom: Int) {
        /** Coordinates are relative to the active root, on a 0 to 1000 scale. */
        fun relativeTo(viewport: Bounds): String? {
            if (viewport.right <= viewport.left || viewport.bottom <= viewport.top) return null

            fun normalize(value: Int, min: Int, max: Int): Long =
                (value.coerceIn(min, max).toLong() - min) * 1000 / (max.toLong() - min)

            val x1 = normalize(left, viewport.left, viewport.right)
            val y1 = normalize(top, viewport.top, viewport.bottom)
            val x2 = normalize(right, viewport.left, viewport.right)
            val y2 = normalize(bottom, viewport.top, viewport.bottom)
            return "[$x1,$y1,$x2,$y2]"
        }
    }

    private val whitespace = Regex("[\\s\\p{Z}]+")

    /** Takes ownership of root and each fetched child. Root depth is zero. */
    fun format(root: Node, maxNodes: Int = 120, maxDepth: Int = 12, maxChars: Int = 3000): String {
        val charLimit = maxChars.coerceIn(0, 16000)
        val depthLimit = maxDepth.coerceAtMost(64)
        // Charge child lookups too, so sparse or stale child lists cannot bypass the limit.
        var remainingNodes = maxNodes.coerceIn(0, 1000) - 1
        val output = StringBuilder()

        fun visit(node: Node, depth: Int, viewport: Bounds) {
            if (node.isPassword) return
            if (node.isVisible) {
                val content = node.content()
                val text = content.text.clean()
                val description = content.description.clean()
                if (text.isNotEmpty() || description.isNotEmpty()) {
                    if (output.isEmpty()) {
                        val packageName = root.packageName.clean()
                        if (packageName.isNotEmpty()) output.append("package: ").append(packageName).append('\n')
                    } else {
                        output.append('\n')
                    }
                    output.append("- ")
                    if (content.clickable) output.append("[clickable] ")
                    if (content.editable) output.append("[editable] ")
                    output.append(text.ifEmpty { description })
                    if (text.isNotEmpty() && description.isNotEmpty() && description != text) {
                        output.append(" / ").append(description)
                    }
                    node.bounds.relativeTo(viewport)?.let { output.append(" @ ").append(it) }
                }
            }
            if (depth >= depthLimit || remainingNodes <= 0 || output.length >= charLimit) return
            for (index in 0 until node.childCount) {
                if (remainingNodes <= 0 || output.length >= charLimit) break
                remainingNodes--
                val child = node.childAt(index) ?: continue
                child.use { visit(it, depth + 1, viewport) }
            }
        }

        root.use {
            if (remainingNodes >= 0 && depthLimit >= 0 && charLimit > 0 && !root.isPassword) {
                visit(root, 0, root.bounds)
            }
        }
        if (output.length <= charLimit) return output.toString()
        val end = if (output[charLimit - 1].isHighSurrogate()) charLimit - 1 else charLimit
        return output.substring(0, end)
    }

    private fun CharSequence?.clean(): String = this?.let { whitespace.replace(it, " ").trim() }.orEmpty()
}
