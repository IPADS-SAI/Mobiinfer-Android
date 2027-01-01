package com.mobiinfer.demo

import android.content.Context
import android.content.Intent
import android.content.res.ColorStateList
import android.graphics.PixelFormat
import android.graphics.Point
import android.hardware.display.DisplayManager
import android.net.Uri
import android.os.Build
import android.os.Looper
import android.provider.Settings
import android.view.ContextThemeWrapper
import android.view.Display
import android.view.Gravity
import android.view.LayoutInflater
import android.view.MotionEvent
import android.view.View
import android.view.ViewConfiguration
import android.view.ViewGroup
import android.view.WindowInsets
import android.view.WindowManager
import androidx.annotation.MainThread
import androidx.annotation.RequiresApi
import androidx.core.content.ContextCompat
import com.mobiinfer.demo.databinding.ViewOmniFloatingPillBinding
import java.util.Locale
import kotlin.math.hypot
import kotlin.math.roundToInt

/** Owned by the background session coordinator. Call all lifecycle methods on the main thread. */
internal class OmniFloatingOverlayController(
    context: Context,
    callbacks: Callbacks,
) {
    interface Callbacks {
        fun onSetMuted(sessionGeneration: Long, muted: Boolean)
        fun onReturnToCall(sessionGeneration: Long)
        fun onHangup(sessionGeneration: Long)
        fun onStopShare(sessionGeneration: Long)
        // Owners that show the Local API Server pill supply these two actions.
        fun onReturnToLocalApiServer(sessionGeneration: Long) = Unit
        fun onStopLocalApiServer(sessionGeneration: Long) = Unit
    }

    private val appContext = context.applicationContext
    private val sessions = OmniFloatingOverlaySessionGuard()
    private var callbacks: Callbacks? = callbacks
    private var window: PillWindow? = null
    private var lastPosition: OmniFloatingPillPosition? = null

    private class PillWindow(
        val manager: WindowManager,
        val binding: ViewOmniFloatingPillBinding,
        val params: WindowManager.LayoutParams,
        var state: OmniFloatingOverlayState,
    ) {
        var usableSize = Point()
        var pillHeight = 0
        var dragging = false
        val isSharing: Boolean
            get() = state.isScreenSharing || state.mode == OmniFloatingPillMode.SCREEN_SHARE
    }

    /** Register a strictly increasing generation when a background-capable session starts. */
    @MainThread
    fun beginSession(sessionGeneration: Long): Boolean {
        checkMainThread()
        if (callbacks == null || !sessions.begin(sessionGeneration)) return false
        removeWindow()
        lastPosition = null
        return true
    }

    @MainThread
    fun showOrUpdate(
        state: OmniFloatingOverlayState,
        isOmniFullDuplexActive: Boolean,
        isAppInBackground: Boolean,
        isSessionEnding: Boolean,
        isLocalApiServerActive: Boolean = false,
        localApiUserExposed: Boolean = false,
    ): OverlayShowResult {
        checkMainThread()
        if (callbacks == null || !sessions.accepts(state.sessionGeneration)) {
            return OverlayShowResult.IGNORED_STALE_SESSION
        }
        if (isSessionEnding) sessions.end(state.sessionGeneration)

        val decision = floatingOverlayShowDecision(
            state,
            isOmniFullDuplexActive,
            isAppInBackground,
            hasOverlayPermission = {
                Build.VERSION.SDK_INT >= Build.VERSION_CODES.O && Settings.canDrawOverlays(appContext)
            },
            isSessionEnding = isSessionEnding,
            isLocalApiServerActive = isLocalApiServerActive,
            localApiUserExposed = localApiUserExposed,
        )
        if (decision != OverlayShowResult.SHOWN) {
            removeWindow()
            return decision
        }

        // Overlay access can change between the Settings check and WindowManager.addView.
        try {
            val current = window
            if (current == null) {
                val newWindow = createWindow(state) ?: return OverlayShowResult.FALLBACK_TO_NOTIFICATION
                window = newWindow
                newWindow.manager.addView(newWindow.binding.root, newWindow.params)
            } else if (current.state != state) {
                current.state = state
                render(current)
                reflow(current)
            }
        } catch (_: WindowManager.BadTokenException) {
            removeWindow()
            return OverlayShowResult.FALLBACK_TO_NOTIFICATION
        } catch (_: WindowManager.InvalidDisplayException) {
            removeWindow()
            return OverlayShowResult.FALLBACK_TO_NOTIFICATION
        } catch (_: SecurityException) {
            removeWindow()
            return OverlayShowResult.FALLBACK_TO_NOTIFICATION
        } catch (_: IllegalArgumentException) {
            removeWindow()
            return OverlayShowResult.FALLBACK_TO_NOTIFICATION
        }
        return if (window != null) OverlayShowResult.SHOWN else OverlayShowResult.FALLBACK_TO_NOTIFICATION
    }

    /** Hide while the same session is in the foreground. It may show again when backgrounded. */
    @MainThread
    fun hide(sessionGeneration: Long) {
        checkMainThread()
        if (sessions.accepts(sessionGeneration)) removeWindow()
    }

    /** Retire this generation before releasing its backend resources or delivering terminal callbacks. */
    @MainThread
    fun endSession(sessionGeneration: Long) {
        checkMainThread()
        if (sessions.end(sessionGeneration)) removeWindow()
    }

    @MainThread
    fun destroy() {
        checkMainThread()
        callbacks = null
        removeWindow()
        lastPosition = null
    }

    private fun createWindow(state: OmniFloatingOverlayState): PillWindow? {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.O) return null
        val display = appContext.getSystemService(DisplayManager::class.java)
            ?.getDisplay(Display.DEFAULT_DISPLAY) ?: return null
        val displayContext = appContext.createDisplayContext(display)
        val type = WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY
        val windowContext = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            displayContext.createWindowContext(type, null)
        } else {
            displayContext
        }
        val manager = windowContext.getSystemService(WindowManager::class.java) ?: return null
        val themedContext = ContextThemeWrapper(windowContext, R.style.Theme_MiniCPMVdemo)
        val binding = ViewOmniFloatingPillBinding.inflate(LayoutInflater.from(themedContext))
        val params = WindowManager.LayoutParams(
            ViewGroup.LayoutParams.WRAP_CONTENT,
            ViewGroup.LayoutParams.WRAP_CONTENT,
            type,
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE,
            PixelFormat.TRANSLUCENT,
        ).apply {
            @Suppress("RtlHardcoded")
            gravity = Gravity.TOP or Gravity.LEFT
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
                setFitInsetsTypes(overlayInsetTypes())
                setFitInsetsIgnoringVisibility(true)
            }
        }
        val newWindow = PillWindow(manager, binding, params, state)
        render(newWindow)
        wireControls(newWindow)
        reflow(newWindow)
        return newWindow
    }

    private fun render(pill: PillWindow) {
        val binding = pill.binding
        val state = pill.state
        val context = binding.root.context
        val isLocalApiServer = state.mode == OmniFloatingPillMode.LOCAL_API_SERVER
        val subtitle = if (isLocalApiServer) renderLocalApiStatus(pill) else renderOmniStatus(pill)
        binding.omniPillSubtitle.text = subtitle
        binding.omniPillSubtitle.visibility = if (subtitle.isEmpty()) View.GONE else View.VISIBLE
        binding.omniPillMute.visibility = if (state.mode.showsMuteButton) View.VISIBLE else View.GONE
        binding.omniPillMute.isEnabled = state.mode.showsMuteButton
        binding.omniPillMute.setImageResource(if (state.isMuted) R.drawable.ic_mic_off else R.drawable.ic_mic)
        binding.omniPillMute.contentDescription = context.getString(
            if (state.isMuted) R.string.omni_pill_unmute else R.string.omni_pill_mute,
        )
        val controlVisibility = if (state.mode.showsSessionControls) View.VISIBLE else View.GONE
        binding.omniPillReturn.visibility = controlVisibility
        binding.omniPillEnd.visibility = controlVisibility
        binding.omniPillReturn.contentDescription = context.getString(
            if (isLocalApiServer) R.string.omni_pill_return_to_local_api else R.string.omni_pill_return_to_call,
        )
        binding.omniPillEnd.setImageResource(
            if (isLocalApiServer || pill.isSharing) R.drawable.ic_omni_pill_stop_share else R.drawable.ic_call_end,
        )
        binding.omniPillEnd.contentDescription = context.getString(
            when {
                isLocalApiServer -> R.string.omni_pill_stop_local_api
                pill.isSharing -> R.string.omni_pill_stop_share
                else -> R.string.omni_pill_hangup
            },
        )
    }

    private fun renderLocalApiStatus(pill: PillWindow): String {
        val binding = pill.binding
        val state = pill.state
        val context = binding.root.context
        binding.omniPillBadge.text = context.getString(R.string.omni_pill_mode_local_api, state.localApiPort)
        val dotColor = if (state.isLocalApiBusy) R.color.primary else R.color.state_success
        binding.omniPillDot.backgroundTintList = ColorStateList.valueOf(ContextCompat.getColor(context, dotColor))
        return formatLocalApiStatus(
            state,
            idle = context.getString(R.string.omni_pill_local_api_idle),
            generating = context.getString(R.string.omni_pill_local_api_generating),
            locale = context.resources.configuration.locales[0] ?: Locale.getDefault(),
        ) { rate ->
            context.getString(R.string.omni_pill_local_api_generating_rate, rate)
        }
    }

    private fun renderOmniStatus(pill: PillWindow): String {
        val binding = pill.binding
        val state = pill.state
        val context = binding.root.context
        val mode = when {
            pill.isSharing -> R.string.omni_pill_mode_screen_share
            state.mode == OmniFloatingPillMode.VIDEO_CALL -> R.string.omni_wechat_video_call
            else -> R.string.omni_pill_mode_voice
        }
        val speechState = if (state.isMuted) OmniFloatingSpeechState.MUTED else state.speechState
        val status = when (speechState) {
            OmniFloatingSpeechState.LISTENING -> R.string.omni_pill_listening
            OmniFloatingSpeechState.SPEAKING -> R.string.omni_pill_speaking
            OmniFloatingSpeechState.MUTED -> R.string.omni_pill_muted
            OmniFloatingSpeechState.CONNECTING -> R.string.omni_pill_connecting
        }
        val dotColor = when (speechState) {
            OmniFloatingSpeechState.LISTENING -> R.color.state_success
            OmniFloatingSpeechState.SPEAKING -> R.color.primary
            OmniFloatingSpeechState.MUTED -> R.color.on_surface_variant
            OmniFloatingSpeechState.CONNECTING -> R.color.state_warning
        }
        binding.omniPillBadge.text = context.getString(
            R.string.omni_pill_mode_status, context.getString(mode), context.getString(status),
        )
        binding.omniPillDot.backgroundTintList = ColorStateList.valueOf(ContextCompat.getColor(context, dotColor))
        return formatFloatingSubtitle(state.subtitlePreview)
    }

    private fun wireControls(pill: PillWindow) {
        val binding = pill.binding
        val generation = pill.state.sessionGeneration
        binding.omniPillMute.setOnClickListener {
            if (isCurrent(pill) && pill.state.mode.showsMuteButton) {
                callbacks?.onSetMuted(generation, !pill.state.isMuted)
            }
        }
        binding.omniPillReturn.setOnClickListener {
            if (isCurrent(pill)) {
                if (pill.state.mode == OmniFloatingPillMode.LOCAL_API_SERVER) {
                    callbacks?.onReturnToLocalApiServer(generation)
                } else {
                    callbacks?.onReturnToCall(generation)
                }
            }
        }
        binding.omniPillEnd.setOnClickListener {
            if (isCurrent(pill)) {
                when {
                    pill.state.mode == OmniFloatingPillMode.LOCAL_API_SERVER ->
                        callbacks?.onStopLocalApiServer(generation)
                    pill.isSharing -> callbacks?.onStopShare(generation)
                    else -> callbacks?.onHangup(generation)
                }
            }
        }
        // The status region doubles as a drag handle. The buttons keep native click handling.
        binding.omniPillStatus.setOnClickListener { binding.omniPillReturn.performClick() }
        binding.omniPillStatus.setOnTouchListener(DragTouchListener(pill))
        binding.root.setOnApplyWindowInsetsListener { view, insets ->
            view.post { if (isCurrent(pill)) reflow(pill) }
            insets
        }
    }

    private inner class DragTouchListener(private val pill: PillWindow) : View.OnTouchListener {
        private val slop = ViewConfiguration.get(pill.binding.root.context).scaledTouchSlop
        private var downX = 0f
        private var downY = 0f
        private var startX = 0
        private var startY = 0
        private var tracking = false

        override fun onTouch(view: View, event: MotionEvent): Boolean {
            if (!isCurrent(pill)) return false
            when (event.actionMasked) {
                MotionEvent.ACTION_DOWN -> {
                    downX = event.rawX
                    downY = event.rawY
                    startX = pill.params.x
                    startY = pill.params.y
                    tracking = true
                    view.isPressed = true
                }
                MotionEvent.ACTION_MOVE, MotionEvent.ACTION_UP -> {
                    if (!tracking) return true
                    val dx = event.rawX - downX
                    val dy = event.rawY - downY
                    if (hypot(dx, dy) > slop) pill.dragging = true
                    val released = event.actionMasked == MotionEvent.ACTION_UP
                    if (pill.dragging) {
                        view.isPressed = false
                        place(pill, startX + dx.roundToInt(), startY + dy.roundToInt(), snap = released)
                    } else if (released) {
                        view.performClick()
                    }
                    if (released) finish(view)
                }
                MotionEvent.ACTION_CANCEL, MotionEvent.ACTION_POINTER_DOWN -> {
                    if (pill.dragging) place(pill, pill.params.x, pill.params.y, snap = true)
                    finish(view)
                }
            }
            return true
        }

        private fun finish(view: View) {
            tracking = false
            pill.dragging = false
            view.isPressed = false
        }
    }

    private fun reflow(pill: PillWindow) {
        val root = pill.binding.root
        pill.usableSize = usableScreenSize(pill.manager)
        val width = minOf(dp(root, 288), pill.usableSize.x).coerceAtLeast(1)
        root.measure(
            View.MeasureSpec.makeMeasureSpec(width, View.MeasureSpec.EXACTLY),
            View.MeasureSpec.makeMeasureSpec(0, View.MeasureSpec.UNSPECIFIED),
        )
        pill.pillHeight = root.measuredHeight
        val position = lastPosition ?: OmniFloatingPillPosition(pill.usableSize.x, dp(root, 72))
        place(pill, position.x, position.y, snap = !pill.dragging, width = width)
    }

    private fun place(pill: PillWindow, x: Int, y: Int, snap: Boolean, width: Int = pill.params.width) {
        val position = snapFloatingPillPosition(
            x, y, pill.usableSize.x, pill.usableSize.y, width, pill.pillHeight,
            safeVerticalMargin = dp(pill.binding.root, 12),
            snapToEdge = snap,
        )
        lastPosition = position
        val params = pill.params
        if (params.x == position.x && params.y == position.y && params.width == width) return
        params.x = position.x
        params.y = position.y
        params.width = width
        if (window !== pill) return
        try {
            pill.manager.updateViewLayout(pill.binding.root, params)
        } catch (_: IllegalArgumentException) {
            removeWindow()
        } catch (_: SecurityException) {
            removeWindow()
        }
    }

    @Suppress("DEPRECATION")
    private fun usableScreenSize(manager: WindowManager): Point {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            val metrics = manager.currentWindowMetrics
            val insets = metrics.windowInsets.getInsetsIgnoringVisibility(overlayInsetTypes())
            return Point(
                metrics.bounds.width() - insets.left - insets.right,
                metrics.bounds.height() - insets.top - insets.bottom,
            )
        }
        return Point().also { manager.defaultDisplay.getSize(it) }
    }

    @RequiresApi(Build.VERSION_CODES.R)
    private fun overlayInsetTypes(): Int = WindowInsets.Type.systemBars() or WindowInsets.Type.displayCutout()

    private fun isCurrent(pill: PillWindow): Boolean =
        window === pill && sessions.accepts(pill.state.sessionGeneration)

    private fun removeWindow() {
        val previous = window ?: return
        window = null
        try {
            previous.manager.removeViewImmediate(previous.binding.root)
        } catch (_: IllegalArgumentException) {
            // WindowManager may have already detached the view.
        }
    }

    private fun dp(view: View, value: Int): Int = (view.resources.displayMetrics.density * value).roundToInt()

    private fun checkMainThread() {
        check(Looper.myLooper() == Looper.getMainLooper()) { "Floating overlay must run on the main thread" }
    }

    companion object {
        /** Build an opt-in Settings intent for an explicit user action. */
        fun buildOverlayPermissionIntent(context: Context): Intent = Intent(
            Settings.ACTION_MANAGE_OVERLAY_PERMISSION,
            Uri.fromParts("package", context.packageName, null),
        )
    }
}
