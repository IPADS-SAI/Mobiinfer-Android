package com.mobiinfer.demo

/**
 * Consecutive-run affinity scheduler for MobiInfer-Android.
 *
 * Pure Kotlin, no Android imports (JVM unit-testable like
 * [DualStackArbitrator.LeaseEngine]).  It only *orders* ready runs and answers
 * "is there a queued run that needs the same native stack?"; admission,
 * memory pressure, thermal and task-removed safety remain owned by
 * [DualStackArbitrator], [MemoryBudget], and HtpLifecycleDefense*.
 *
 * Not wired into a production producer in this branch; the feature is
 * default-off.  A batch producer would submit runs here and arm a bounded
 * keep-warm lease through [RunAffinityLease].
 */

enum class RunStackKind { LLM, IMAGE, OMNI }

/** An exclusive native execution stack. Two different keys never co-reside for MoE LLMs. */
sealed interface RunStackKey {
    val kind: RunStackKind
    val stableKey: String

    data class Llm(
        val modelId: String,
        val backend: String,
        val mmproj: Boolean = false,
    ) : RunStackKey {
        override val kind: RunStackKind get() = RunStackKind.LLM
        override val stableKey: String get() = "llm:$modelId:$backend:$mmproj"
    }

    data class Image(val modelId: String) : RunStackKey {
        override val kind: RunStackKind get() = RunStackKind.IMAGE
        override val stableKey: String get() = "image:$modelId"
    }

    data class Omni(val modelId: String, val mode: String) : RunStackKey {
        override val kind: RunStackKind get() = RunStackKind.OMNI
        override val stableKey: String get() = "omni:$modelId:$mode"
    }
}

/**
 * One bounded unit of work on one stack (an LLM turn, an image draw, a TTS/Omni call).
 * [dependencies] are ids of runs that must finish before this one may become ready.
 * [priority] is used only among runs that are ready and outside the affinity pick.
 */
data class RunRequest(
    val id: String,
    val stack: RunStackKey,
    val dependencies: Set<String> = emptySet(),
    val priority: Int = 0,
    val enqueuedAtNs: Long = 0L,
)

/**
 * Delay-bounded stack-affinity dispatcher.
 *
 * Invariants:
 *  - A run is ready iff all its dependencies are in [completed].
 *  - While at least one ready run exists and no ready run has waited at least
 *    [maxDelayNs], a ready run on [lastStack] is chosen first (affinity).
 *  - Once any ready run reaches the delay budget, the oldest such run is chosen
 *    (bounded delay; no starvation by an endless same-stack stream).
 *  - The scheduler never changes a stack's residency itself and never bypasses
 *    the memory/thermal admission policy.
 *
 * [maxDelayNs] is the policy knob: 0 disables affinity reordering (FIFO);
 * a small value is a "delay scheduling" budget (Zaharia et al. EuroSys '10).
 */
class RunAffinityScheduler(
    private val maxDelayNs: Long = 5_000_000_000L,
) {
    private val pending = LinkedHashMap<String, RunRequest>()
    private val readySinceNs = HashMap<String, Long>()
    private val completed = HashSet<String>()
    private var lastStack: RunStackKey? = null

    val pendingCount: Int get() = pending.size
    val completedCount: Int get() = completed.size
    val currentStack: RunStackKey? get() = lastStack

    fun submit(run: RunRequest) {
        require(run.id.isNotEmpty()) { "run id must not be empty" }
        require(run.dependencies.isEmpty() || run.id !in run.dependencies) { "run cannot depend on itself" }
        require(run.id !in pending) { "duplicate run id ${run.id}" }
        require(run.id !in completed) { "run id ${run.id} already completed" }
        pending[run.id] = run
    }

    private fun isReady(run: RunRequest): Boolean = run.dependencies.all { it in completed }

    /**
     * Picks the next run to execute without removing it from the queue.
     * Callers that will execute it should call [onRunStarted] then [onRunFinished].
     */
    fun nextReady(nowNs: Long): RunRequest? {
        val ready = pending.values.filter(::isReady)
        if (ready.isEmpty()) return null
        for (run in ready) readySinceNs.putIfAbsent(run.id, nowNs)

        // delay scheduling: once a ready run hits the budget, it wins.
        val aged = ready.filter { nowNs - (readySinceNs[it.id] ?: nowNs) >= maxDelayNs }
        if (aged.isNotEmpty()) {
            return aged.minWith(BY_PRIORITY)
        }

        val current = lastStack
        if (current != null) {
            val same = ready.filter { it.stack == current }
            if (same.isNotEmpty()) return same.minWith(BY_PRIORITY)
        }
        // no warm stack to prefer: choose highest priority / oldest.
        return ready.minWith(BY_PRIORITY)
    }

    /** Must be called when the chosen run begins; it leaves the pending queue. */
    fun onRunStarted(run: RunRequest) {
        val removed = pending.remove(run.id)
        require(removed != null) { "run ${run.id} is not pending" }
        readySinceNs.remove(run.id)
    }

    /** Must be called when the run ends (success or failure); dependents may now be ready. */
    fun onRunFinished(run: RunRequest) {
        completed.add(run.id)
        lastStack = run.stack
    }

    /** Affinity hint for lifecycle controllers, e.g. skip the 60 s idle unload. */
    fun hasReadySameStack(stack: RunStackKey): Boolean =
        pending.values.any { it.stack == stack && isReady(it) }

    /** Any queued same-stack run, even if it still has dependencies (weaker hint). */
    fun hasQueuedSameStack(stack: RunStackKey): Boolean =
        pending.values.any { it.stack == stack }

    private companion object {
        val BY_PRIORITY: Comparator<RunRequest> =
            compareByDescending<RunRequest> { it.priority }
                .thenBy { it.enqueuedAtNs }
                .thenBy { it.id }
    }
}
