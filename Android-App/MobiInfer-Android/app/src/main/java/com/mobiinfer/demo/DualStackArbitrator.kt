package com.mobiinfer.demo

import com.mobiinfer.demo.imagegen.MemoryBudget
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.delay
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.withContext

/**
 * Typed, recoverable conflict thrown when the opposite NPU/memory inference
 * stack (`ImageEngine` vs `LlamaEngine`) actively owns the shared Hexagon HTP0
 * execution domain or is transitioning ownership.
 *
 * Callers must NOT transition a healthy resident `LlamaEngine` into
 * [LlamaState.Error] when this exception is raised before execution begins.
 */
class DualStackBusyException(
    val reason: Reason,
    message: String,
) : IllegalStateException(message) {
    enum class Reason {
        IMAGE_GENERATION_ACTIVE,
        LLM_GENERATION_ACTIVE,
        STACK_TRANSITION_IN_PROGRESS,
    }
}

/**
 * Process-wide execution lease and residency arbitrator between the chat/LLM
 * stack ([LlamaEngine] / `libmobiinfer.so`) and the text-to-image stack
 * ([ImageEngine] / `libimagegen.so`).
 *
 * Both native libraries statically link independent `ggml-hexagon` backends
 * that compete for the same Qualcomm FastRPC / SMMU / DMA-BUF pool and `HTP0`
 * hardware. Running both concurrently — or keeping a Hexagon MoE model (whose
 * shared prefill delta pool expands dynamically by gigabytes) resident alongside
 * a loaded `sdcpp` diffusion/VAE stack — triggers HTTP 503 MoE prefill pool
 * allocation failures and native `SIGABRT` crashes.
 *
 * Lock-ordering & deadlock invariant:
 * - [LeaseEngine]'s internal `lock` protects ONLY fast in-memory counters and
 *   transitions (never held across suspending, I/O, or native dispatcher calls).
 * - Cross-stack eviction transitions (`EVICTING_LLM_FOR_IMAGE` and
 *   `EVICTING_IMAGE_FOR_LLM`) are mutually exclusive with each other and with
 *   active leases on the opposite stack, guaranteeing zero AB-BA deadlocks
 *   between `llamaDispatcher` and `ImageEngine.nativeDispatcher` and zero
 *   TOCTOU windows between eviction and lease acquisition.
 */
object DualStackArbitrator {

    enum class ActiveStack {
        IDLE,
        LLM,
        IMAGE,
        TRANSITIONING,
    }

    enum class Transition {
        NONE,
        EVICTING_LLM_FOR_IMAGE,
        EVICTING_IMAGE_FOR_LLM,
    }

    enum class ImageAdmissionAction {
        /** Safe to proceed into IMAGE lease without unloading any LLM. */
        PROCEED,

        /** Resident idle LLM cannot coexist (MoE, external API, or tight RAM): unload before IMAGE lease. */
        UNLOAD_LLM_FIRST,

        /** LLM is actively executing (in-app or external `:8080`): reject cleanly without contention. */
        REJECT_LLM_BUSY,
    }

    enum class LlmAdmissionAction {
        /** Safe to proceed immediately and acquire an LLM execution lease. */
        PROCEED,

        /**
         * An idle `ImageEngine` is loaded (or has an async `destroy()` teardown
         * still draining on `imagegen-native`) and must be released/drained
         * before LLM loading or inference touches HTP0 / MoE memory.
         */
        RELEASE_IMAGE_FIRST,

        /** `ImageEngine` is actively loading/generating; fail fast without HTP0 contention. */
        REJECT_IMAGE_BUSY,
    }

    data class Snapshot(
        val llmLeases: Int,
        val imageLeases: Int,
        val transition: Transition,
        val pendingImageTeardown: Boolean,
    ) {
        val activeStack: ActiveStack
            get() = when {
                transition != Transition.NONE -> ActiveStack.TRANSITIONING
                imageLeases > 0 -> ActiveStack.IMAGE
                llmLeases > 0 -> ActiveStack.LLM
                else -> ActiveStack.IDLE
            }
    }

    /**
     * Pure JVM-testable admission decision executed before any LLM load,
     * prefill, generation turn, or external Local API bind.
     */
    fun decideLlmAdmission(
        imageActive: Boolean,
        imageLoaded: Boolean,
        pendingImageTeardown: Boolean,
        isTargetLlmMoe: Boolean,
        exposingExternalApi: Boolean,
        memAvailableBytes: Long,
    ): LlmAdmissionAction {
        if (imageActive) return LlmAdmissionAction.REJECT_IMAGE_BUSY
        if (pendingImageTeardown) return LlmAdmissionAction.RELEASE_IMAGE_FIRST
        if (!imageLoaded) return LlmAdmissionAction.PROCEED
        if (isTargetLlmMoe || exposingExternalApi) return LlmAdmissionAction.RELEASE_IMAGE_FIRST
        if (memAvailableBytes <= 0L ||
            memAvailableBytes < MemoryBudget.MIN_FREE_FOR_DENSE_LLM_WITH_WARM_IMAGE_BYTES
        ) {
            return LlmAdmissionAction.RELEASE_IMAGE_FIRST
        }
        return LlmAdmissionAction.PROCEED
    }

    /**
     * Isolated, JVM-testable atomic lease state machine backing [DualStackArbitrator].
     */
    internal class LeaseEngine {
        private val lock = Any()
        private var llmLeases = 0
        private var exclusiveLlmLease = false
        private var imageLeases = 0
        private var enqueuingImageTeardown = 0
        private var transition = Transition.NONE
        private var imageTeardownQueuedGen = 0L
        private var imageTeardownDrainedGen = 0L
        private var everTouchedImageEngine = false

        private val _activeStack = MutableStateFlow(ActiveStack.IDLE)
        val activeStackFlow: StateFlow<ActiveStack> = _activeStack.asStateFlow()

        private fun publishLocked() {
            val next = when {
                transition != Transition.NONE || enqueuingImageTeardown > 0 -> ActiveStack.TRANSITIONING
                imageLeases > 0 -> ActiveStack.IMAGE
                llmLeases > 0 -> ActiveStack.LLM
                else -> ActiveStack.IDLE
            }
            if (_activeStack.value != next) {
                _activeStack.value = next
            }
        }

        fun snapshot(): Snapshot = synchronized(lock) {
            Snapshot(
                llmLeases = llmLeases,
                imageLeases = imageLeases,
                transition = transition,
                pendingImageTeardown = imageTeardownQueuedGen > imageTeardownDrainedGen || enqueuingImageTeardown > 0,
            )
        }

        val isImageActive: Boolean
            get() = synchronized(lock) {
                imageLeases > 0 ||
                    transition == Transition.EVICTING_LLM_FOR_IMAGE ||
                    enqueuingImageTeardown > 0
            }

        val isLlmActive: Boolean
            get() = synchronized(lock) {
                llmLeases > 0 || transition == Transition.EVICTING_IMAGE_FOR_LLM
            }

        fun hasPendingImageTeardown(): Boolean = synchronized(lock) {
            imageTeardownQueuedGen > imageTeardownDrainedGen || enqueuingImageTeardown > 0
        }

        fun hasEverTouchedImageEngine(): Boolean = synchronized(lock) {
            everTouchedImageEngine
        }

        /**
         * Wraps an asynchronous `ImageEngine.destroy()` call so no LLM thread
         * can either slip past the FIFO barrier before `freeNative()` is
         * enqueued OR observe `instance == null && !pendingTeardown` in the
         * reverse window.
         *
         * `lock` is NEVER held while [destroyCall] runs (zero nested-lock risk
         * with `ImageEngine.Companion`); instead `enqueuingImageTeardown > 0`
         * acts as an active-image fence while [destroyCall] enqueues
         * `freeNative()`, and `finally` atomically increments
         * `imageTeardownQueuedGen` while clearing the fence.
         */
        fun destroyImageEngineAsync(destroyCall: () -> Unit) {
            synchronized(lock) {
                everTouchedImageEngine = true
                enqueuingImageTeardown++
                publishLocked()
            }
            try {
                destroyCall()
            } finally {
                synchronized(lock) {
                    imageTeardownQueuedGen++
                    if (enqueuingImageTeardown > 0) {
                        enqueuingImageTeardown--
                    }
                    publishLocked()
                }
            }
        }

        /**
         * Releases an idle `ImageEngine` context only if neither stack holds an
         * active lease or transition (e.g. post-tool cleanup before chat reload),
         * blocking concurrent `:8081` Image API or LLM entries across the
         * release window so an in-flight draw can never have its native context
         * freed out from under it.
         */
        suspend fun releaseIdleImageIfUnowned(
            isExternalImageBusy: () -> Boolean,
            release: suspend () -> Unit,
        ): Boolean {
            val claimed = synchronized(lock) {
                if (imageLeases > 0 ||
                    llmLeases > 0 ||
                    transition != Transition.NONE ||
                    enqueuingImageTeardown > 0 ||
                    isExternalImageBusy()
                ) {
                    false
                } else {
                    everTouchedImageEngine = true
                    transition = Transition.EVICTING_IMAGE_FOR_LLM
                    publishLocked()
                    true
                }
            }
            if (!claimed) return false
            try {
                withContext(NonCancellable) {
                    release()
                }
            } finally {
                synchronized(lock) {
                    if (transition == Transition.EVICTING_IMAGE_FOR_LLM) {
                        transition = Transition.NONE
                        publishLocked()
                    }
                }
            }
            return true
        }

        fun markImageEngineTouched() {
            synchronized(lock) {
                everTouchedImageEngine = true
            }
        }

        /**
         * Bounded cancellation-aware wait used by interactive UI image draws
         * immediately after cancelling an active in-app chat turn, giving the
         * unwinding coroutine a brief window to release its LLM lease.
         */
        suspend fun awaitLlmIdle(
            timeoutMs: Long,
            pollIntervalMs: Long = 25L,
            isExternalBusy: suspend () -> Boolean = { false },
            nowMs: () -> Long = { System.nanoTime() / 1_000_000L },
        ): Boolean {
            val deadline = nowMs() + timeoutMs.coerceAtLeast(0L)
            while (true) {
                currentCoroutineContext().ensureActive()
                val leaseFree = synchronized(lock) {
                    llmLeases == 0 && transition == Transition.NONE
                }
                if (leaseFree && !isExternalBusy()) {
                    return true
                }
                if (nowMs() >= deadline) {
                    return false
                }
                delay(pollIntervalMs.coerceAtLeast(1L))
            }
        }

        /**
         * Executes [block] under an exclusive IMAGE execution lease with zero
         * TOCTOU window between admission check, optional LLM unload, and
         * IMAGE execution.
         *
         * 1. Atomically claims [Transition.EVICTING_LLM_FOR_IMAGE] (blocking
         *    all concurrent LLM loads/turns/prefills and concurrent image ops).
         * 2. Evaluates [evaluateAdmission] outside the lock while protected by
         *    the transition state, unloading the idle LLM when required.
         * 3. Atomically promotes `transition -> NONE, imageLeases = 1` and
         *    executes [block].
         */
        suspend fun <T> withImageLease(
            evaluateAdmission: suspend () -> ImageAdmissionAction,
            unloadLlm: suspend () -> Boolean,
            onLlmUnloaded: () -> Unit = {},
            onBusy: (DualStackBusyException.Reason) -> Nothing,
            onUnloadFailed: () -> Nothing,
            block: suspend () -> T,
        ): T {
            currentCoroutineContext().ensureActive()

            var enteredTransition = false
            var busyReason: DualStackBusyException.Reason? = null
            synchronized(lock) {
                everTouchedImageEngine = true
                if (llmLeases == 0 && imageLeases == 0 && transition == Transition.NONE && enqueuingImageTeardown == 0) {
                    transition = Transition.EVICTING_LLM_FOR_IMAGE
                    enteredTransition = true
                    publishLocked()
                } else {
                    busyReason = when {
                        imageLeases > 0 ||
                            transition == Transition.EVICTING_LLM_FOR_IMAGE ||
                            enqueuingImageTeardown > 0 ->
                            DualStackBusyException.Reason.IMAGE_GENERATION_ACTIVE
                        llmLeases > 0 || transition == Transition.EVICTING_IMAGE_FOR_LLM ->
                            DualStackBusyException.Reason.LLM_GENERATION_ACTIVE
                        else -> DualStackBusyException.Reason.STACK_TRANSITION_IN_PROGRESS
                    }
                }
            }
            if (!enteredTransition) {
                onBusy(busyReason ?: DualStackBusyException.Reason.STACK_TRANSITION_IN_PROGRESS)
            }

            var leaseAcquired = false
            try {
                when (evaluateAdmission()) {
                    ImageAdmissionAction.REJECT_LLM_BUSY -> onBusy(DualStackBusyException.Reason.LLM_GENERATION_ACTIVE)
                    ImageAdmissionAction.UNLOAD_LLM_FIRST -> {
                        val unloaded = unloadLlm()
                        if (!unloaded) {
                            onUnloadFailed()
                        }
                        onLlmUnloaded()
                    }
                    ImageAdmissionAction.PROCEED -> Unit
                }
                currentCoroutineContext().ensureActive()
                synchronized(lock) {
                    transition = Transition.NONE
                    imageLeases = 1
                    leaseAcquired = true
                    publishLocked()
                }
            } finally {
                if (!leaseAcquired) {
                    synchronized(lock) {
                        if (transition == Transition.EVICTING_LLM_FOR_IMAGE) {
                            transition = Transition.NONE
                            publishLocked()
                        }
                    }
                }
            }

            return try {
                block()
            } finally {
                synchronized(lock) {
                    if (imageLeases > 0) {
                        imageLeases--
                    }
                    publishLocked()
                }
            }
        }

        /**
         * Executes [block] under an LLM execution lease (re-entrant when an
         * outer LLM call already holds the lease AND [decideLlmAdmission] still
         * evaluates to [LlmAdmissionAction.PROCEED], e.g. `prepareLocalApiModel`
         * invoking `loadModel` after already releasing any idle `ImageEngine`).
         *
         * Rejects immediately with [DualStackBusyException] while `ImageEngine`
         * is active, or when another LLM call holds a lease while this caller
         * requires releasing `ImageEngine` / draining an async teardown (never
         * bypasses MoE / `:8080` / teardown admission checks).
         *
         * When [allowImageEviction] is `false` (opportunistic background vision
         * prewarm), rejects cleanly instead of evicting a warm `ImageEngine`.
         */
        suspend fun <T> withLlmLease(
            isTargetLlmMoe: Boolean,
            exposingExternalApi: Boolean = false,
            allowImageEviction: Boolean = true,
            memAvailableBytes: () -> Long,
            isExternalImageBusy: () -> Boolean,
            isImageLoaded: () -> Boolean,
            releaseIdleImage: suspend () -> Unit,
            drainImageTeardown: suspend () -> Unit,
            exclusive: Boolean = false,
            block: suspend () -> T,
        ): T {
            currentCoroutineContext().ensureActive()
            // Sample MemAvailable strictly outside `lock` so file I/O or Binder IPC
            // never runs inside the synchronization critical section.
            val sampledAvail = if (!isTargetLlmMoe && !exposingExternalApi && isImageLoaded()) {
                memAvailableBytes()
            } else {
                0L
            }

            var enteredTransition = false
            var leaseAcquired = false
            var targetTeardownGen = 0L
            var rejectReason: DualStackBusyException.Reason? = null

            synchronized(lock) {
                if (exclusiveLlmLease || (exclusive && llmLeases > 0)) {
                    rejectReason = DualStackBusyException.Reason.LLM_GENERATION_ACTIVE
                } else if (transition == Transition.EVICTING_IMAGE_FOR_LLM) {
                    rejectReason = DualStackBusyException.Reason.STACK_TRANSITION_IN_PROGRESS
                } else {
                    val imageActive = imageLeases > 0 ||
                        transition == Transition.EVICTING_LLM_FOR_IMAGE ||
                        enqueuingImageTeardown > 0 ||
                        isExternalImageBusy()
                    val pendingTeardown = imageTeardownQueuedGen > imageTeardownDrainedGen
                    val imageLoaded = isImageLoaded()
                    when (
                        decideLlmAdmission(
                            imageActive = imageActive,
                            imageLoaded = imageLoaded,
                            pendingImageTeardown = pendingTeardown,
                            isTargetLlmMoe = isTargetLlmMoe,
                            exposingExternalApi = exposingExternalApi,
                            memAvailableBytes = sampledAvail,
                        )
                    ) {
                        LlmAdmissionAction.REJECT_IMAGE_BUSY -> {
                            rejectReason = DualStackBusyException.Reason.IMAGE_GENERATION_ACTIVE
                        }
                        LlmAdmissionAction.PROCEED -> {
                            // Covers both cold entry (llmLeases == 0) and safe nested calls
                            // (llmLeases > 0 where no image release or teardown drain is needed).
                            llmLeases++
                            exclusiveLlmLease = exclusive
                            leaseAcquired = true
                            publishLocked()
                        }
                        LlmAdmissionAction.RELEASE_IMAGE_FIRST -> {
                            when {
                                !allowImageEviction -> {
                                    rejectReason = DualStackBusyException.Reason.IMAGE_GENERATION_ACTIVE
                                }
                                llmLeases > 0 -> {
                                    // Never bypass MoE / external-API / async-teardown release
                                    // while another LLM turn (e.g. co-resident dense chat) is active.
                                    rejectReason = DualStackBusyException.Reason.LLM_GENERATION_ACTIVE
                                }
                                else -> {
                                    transition = Transition.EVICTING_IMAGE_FOR_LLM
                                    targetTeardownGen = imageTeardownQueuedGen
                                    enteredTransition = true
                                    publishLocked()
                                }
                            }
                        }
                    }
                }
            }

            rejectReason?.let { reason ->
                throw DualStackBusyException(
                    reason = reason,
                    message = when (reason) {
                        DualStackBusyException.Reason.IMAGE_GENERATION_ACTIVE ->
                            "Image generation is actively using the NPU; retry after it finishes."
                        DualStackBusyException.Reason.STACK_TRANSITION_IN_PROGRESS ->
                            "NPU stack ownership transition is already in progress; retry shortly."
                        DualStackBusyException.Reason.LLM_GENERATION_ACTIVE ->
                            "Chat model is actively generating; retry shortly."
                    },
                )
            }

            if (enteredTransition) {
                try {
                    currentCoroutineContext().ensureActive()
                    if (isImageLoaded()) {
                        withContext(NonCancellable) {
                            releaseIdleImage()
                        }
                    }
                    withContext(NonCancellable) {
                        drainImageTeardown()
                    }
                    currentCoroutineContext().ensureActive()
                    if (isExternalImageBusy() || isImageLoaded()) {
                        throw DualStackBusyException(
                            reason = DualStackBusyException.Reason.IMAGE_GENERATION_ACTIVE,
                            message = "Image stack is still resident or active on the NPU; retry shortly.",
                        )
                    }
                    synchronized(lock) {
                        // The FIFO barrier only covers destroys queued before it ran.
                        // Commit the lease under the same lock that publishes new destroys.
                        if (enqueuingImageTeardown > 0 || imageTeardownQueuedGen != targetTeardownGen) {
                            throw DualStackBusyException(
                                reason = DualStackBusyException.Reason.IMAGE_GENERATION_ACTIVE,
                                message = "Image teardown changed during admission; retry shortly.",
                            )
                        }
                        if (targetTeardownGen > imageTeardownDrainedGen) {
                            imageTeardownDrainedGen = targetTeardownGen
                        }
                        transition = Transition.NONE
                        llmLeases++
                        exclusiveLlmLease = exclusive
                        leaseAcquired = true
                        publishLocked()
                    }
                } finally {
                    if (!leaseAcquired) {
                        synchronized(lock) {
                            if (transition == Transition.EVICTING_IMAGE_FOR_LLM) {
                                transition = Transition.NONE
                                publishLocked()
                            }
                        }
                    }
                }
            }

            return try {
                block()
            } finally {
                synchronized(lock) {
                    if (llmLeases > 0) {
                        llmLeases--
                        if (exclusive) exclusiveLlmLease = false
                    }
                    publishLocked()
                }
            }
        }

        internal fun resetForTest() {
            synchronized(lock) {
                llmLeases = 0
                exclusiveLlmLease = false
                imageLeases = 0
                enqueuingImageTeardown = 0
                transition = Transition.NONE
                imageTeardownQueuedGen = 0L
                imageTeardownDrainedGen = 0L
                everTouchedImageEngine = false
                publishLocked()
            }
        }
    }

    internal val leaseEngine = LeaseEngine()

    val activeStackFlow: StateFlow<ActiveStack>
        get() = leaseEngine.activeStackFlow

    val isImageActive: Boolean
        get() = leaseEngine.isImageActive

    val isLlmActive: Boolean
        get() = leaseEngine.isLlmActive

    fun destroyImageEngineAsync(engine: ImageEngine) {
        leaseEngine.destroyImageEngineAsync { engine.destroy() }
    }

    suspend fun releaseIdleImageEngineIfUnowned(engine: ImageEngine?): Boolean {
        if (engine == null || engine.isDestroyed || !engine.isLoaded) return false
        return leaseEngine.releaseIdleImageIfUnowned(
            isExternalImageBusy = { isProcessImageBusy() },
            release = {
                try {
                    engine.destroyIfLoaded()
                } finally {
                    ImageLocalApiController.syncLoadedModelState()
                }
            },
        )
    }

    fun isProcessImageBusy(): Boolean {
        if (leaseEngine.isImageActive) return true
        if (ImageLocalApiController.isBusy || ImageLocalApiController.isInteractiveEngineActive()) {
            return true
        }
        val engine = ImageEngine.getInstanceOrNull() ?: return false
        val st = engine.state.value
        return engine.isGenerating || st is ImageState.LoadingModel || st is ImageState.Initializing
    }

    fun isProcessImageLoaded(): Boolean {
        val engine = ImageEngine.getInstanceOrNull() ?: return false
        return engine.isLoaded && !engine.isDestroyed
    }

    suspend fun awaitLlmIdle(
        timeoutMs: Long,
        isExternalBusy: suspend () -> Boolean = { false },
    ): Boolean = leaseEngine.awaitLlmIdle(
        timeoutMs = timeoutMs,
        isExternalBusy = isExternalBusy,
    )

    suspend fun <T> withImageLease(
        evaluateAdmission: suspend () -> ImageAdmissionAction,
        unloadLlm: suspend () -> Boolean,
        onLlmUnloaded: () -> Unit = {},
        onBusy: (DualStackBusyException.Reason) -> Nothing,
        onUnloadFailed: () -> Nothing,
        block: suspend () -> T,
    ): T = leaseEngine.withImageLease(
        evaluateAdmission = evaluateAdmission,
        unloadLlm = unloadLlm,
        onLlmUnloaded = onLlmUnloaded,
        onBusy = onBusy,
        onUnloadFailed = onUnloadFailed,
        block = {
            OmniWarmSessions.evictAndAwait()
            block()
        },
    )

    suspend fun <T> withLlmLease(
        isTargetLlmMoe: Boolean,
        exposingExternalApi: Boolean = false,
        allowImageEviction: Boolean = true,
        memAvailableBytes: () -> Long,
        exclusive: Boolean = false,
        preserveWarmOmni: Boolean = false,
        block: suspend () -> T,
    ): T {
        if (!preserveWarmOmni) OmniWarmSessions.evictAndAwait()
        return leaseEngine.withLlmLease(
            isTargetLlmMoe = isTargetLlmMoe,
            exposingExternalApi = exposingExternalApi,
            allowImageEviction = allowImageEviction,
            memAvailableBytes = memAvailableBytes,
            isExternalImageBusy = { isProcessImageBusy() },
            isImageLoaded = { isProcessImageLoaded() },
            releaseIdleImage = { releaseIdleImageEngineProcessWide() },
            drainImageTeardown = { drainImageTeardownProcessWide() },
            exclusive = exclusive,
            block = {
                // An ending Omni call could have offered its handle while this lease was being acquired.
                if (preserveWarmOmni) OmniWarmSessions.awaitDisposal() else OmniWarmSessions.evictAndAwait()
                block()
            },
        )
    }

    private suspend fun releaseIdleImageEngineProcessWide() {
        val engine = ImageEngine.getInstanceOrNull() ?: return
        if (!engine.isLoaded || engine.isDestroyed) return
        leaseEngine.markImageEngineTouched()
        CriticalLog.log("dual-stack", "releasing idle ImageEngine before LLM execution")
        try {
            engine.destroyIfLoaded()
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            CriticalLog.log("dual-stack", "failed to release idle ImageEngine: ${e.javaClass.simpleName}: ${e.message}")
            throw e
        } finally {
            ImageLocalApiController.syncLoadedModelState()
        }
    }

    private suspend fun drainImageTeardownProcessWide() {
        if (!leaseEngine.hasEverTouchedImageEngine() && ImageEngine.getInstanceOrNull() == null) {
            return
        }
        // Single-threaded FIFO barrier: returns strictly after any previously
        // enqueued ImageEngine.destroy() -> freeNative() completes on imagegen-native.
        withContext(ImageEngine.nativeDispatcher) { Unit }
    }

    internal fun resetForTest() {
        leaseEngine.resetForTest()
    }
}
