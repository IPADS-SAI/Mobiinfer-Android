package com.mobiinfer.demo

import android.content.ComponentCallbacks2
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference

/**
 * P3 (A1) 内存压力请求的原因与优先级。
 *
 * 数字越大越紧迫；合并时只保留最紧迫的一条。UI_HIDDEN 只表示界面不可见，
 * **不是**内存紧急事件：它只被记录为“后台提示”，不触发预算动作。
 * DEBUG_INJECT 留给 A3 的 debug 注入通道，A1 只定义语义。
 */
enum class MoePressureReason(val priority: Int, val actionable: Boolean) {
    RUNNING_CRITICAL(3, true),
    ON_LOW_MEMORY(3, true),
    DEBUG_INJECT(3, true),
    RUNNING_LOW(2, true),
    UI_HIDDEN(1, false),
}

/**
 * 一次被合并后的压力请求。epoch 是 context owner 的生命周期代号：owner 每次
 * 成功加载模型 / 销毁时都会推进 epoch，旧 epoch 的请求在消费前被拒绝。
 */
data class MoePressureRequest(
    val id: Long,
    val epoch: Long,
    val reason: MoePressureReason,
    val priority: Int = reason.priority,
    val requestCount: Int = 1,
    val requestedAtMs: Long,
    val attempts: Int = 0,
)

data class MoePressureSnapshot(
    val epoch: Long,
    val pending: MoePressureRequest?,
    val offered: Long,
    val merged: Long,
    val consumed: Long,
    val requeued: Long,
    val staleDropped: Long,
    val clearedDuringLifecycle: Long,
)

/**
 * 有界、可合并的请求槽（P3 A1）。
 *
 * 线程契约：
 * - [offer] 可从主线程/任意线程调用：只做一次 CAS，不分配 native buffer、不做
 *   大 /proc 采样、不调用任何 llama API。
 * - [beginEpoch] / [takeIfCurrent] / [relicense] 由 context owner 串行调用。
 * - 队列本身**不**提供 context 串行化；serialize 由 owner（LlamaEngine 的
 *   llamaDispatcher）负责。这里的原子操作只保护请求槽的状态。
 */
class MoePressureQueue(
    private val clock: () -> Long = { System.nanoTime() / 1_000_000L },
) {
    private val pending = AtomicReference<MoePressureRequest?>(null)
    private val nextId = AtomicLong(1L)
    private val epoch = AtomicLong(0L)

    private val offered = AtomicLong(0L)
    private val merged = AtomicLong(0L)
    private val consumed = AtomicLong(0L)
    private val requeued = AtomicLong(0L)
    private val staleDropped = AtomicLong(0L)
    private val clearedDuringLifecycle = AtomicLong(0L)

    val currentEpoch: Long get() = epoch.get()

    fun hasPending(): Boolean = pending.get() != null

    /** Read-only view of the pending slot (never consumes it). */
    fun peekPending(): MoePressureRequest? = pending.get()

    /**
     * 推进 context owner epoch 并清空旧请求。只在 owner 创建/销毁时调用：
     * 回调早于模型加载、或销毁进行中的请求都因此被拒绝，而不是跨生命周期执行。
     */
    fun beginEpoch(): Long {
        val next = epoch.incrementAndGet()
        if (pending.getAndSet(null) != null) {
            clearedDuringLifecycle.incrementAndGet()
        }
        return next
    }

    /**
     * 主线程路径：入队/合并。返回最终入队的请求，便于调用方打点。
     * 槽位有界：并发 offer 只会留下一条最紧迫的请求。
     */
    fun offer(reason: MoePressureReason): MoePressureRequest {
        val e = epoch.get()
        val now = clock()
        val fresh = MoePressureRequest(
            id = nextId.getAndIncrement(),
            epoch = e,
            reason = reason,
            priority = reason.priority,
            requestedAtMs = now,
        )
        while (true) {
            val cur = pending.get()
            val didMerge = cur != null && cur.epoch == e
            val winner = when {
                cur == null -> fresh
                cur.epoch != e -> fresh
                fresh.priority > cur.priority -> fresh.copy(requestCount = cur.requestCount + 1)
                else -> cur.copy(requestCount = cur.requestCount + 1)
            }
            if (pending.compareAndSet(cur, winner)) {
                offered.incrementAndGet()
                if (didMerge) merged.incrementAndGet()
                return winner
            }
        }
    }

    /**
     * owner 空闲时取一条属于当前 epoch 的请求。epoch 不匹配的残留请求被丢弃并计数；
     * 与其它消费者竞争失败时返回 null（不会重复执行）。
     */
    fun takeIfCurrent(ownerEpoch: Long): MoePressureRequest? {
        while (true) {
            val cur = pending.get() ?: return null
            if (cur.epoch != ownerEpoch) {
                if (pending.compareAndSet(cur, null)) {
                    staleDropped.incrementAndGet()
                    return null
                }
                continue
            }
            if (pending.compareAndSet(cur, null)) {
                consumed.incrementAndGet()
                return cur
            }
        }
    }

    /**
     * 把没能在安全点执行的请求放回槽位（例如 owner 正忙）。保留原 id/epoch/原因，
     * 增加 attempts；若期间有更紧迫的新请求则合并，不会丢事件也不会自旋。
     */
    fun requeue(request: MoePressureRequest) {
        val retry = request.copy(
            attempts = request.attempts + 1,
            requestedAtMs = clock(),
        )
        while (true) {
            val cur = pending.get()
            val winner = when {
                cur == null -> retry
                cur.epoch != retry.epoch -> retry
                retry.priority > cur.priority -> retry.copy(requestCount = cur.requestCount + 1)
                else -> cur.copy(
                    requestCount = cur.requestCount + 1,
                    attempts = maxOf(cur.attempts, retry.attempts),
                )
            }
            if (pending.compareAndSet(cur, winner)) {
                requeued.incrementAndGet()
                return
            }
        }
    }

    fun snapshot(): MoePressureSnapshot = MoePressureSnapshot(
        epoch = epoch.get(),
        pending = pending.get(),
        offered = offered.get(),
        merged = merged.get(),
        consumed = consumed.get(),
        requeued = requeued.get(),
        staleDropped = staleDropped.get(),
        clearedDuringLifecycle = clearedDuringLifecycle.get(),
    )
}

/**
 * 明确的事件映射：不做 level 数字的连续严重度比较，也不把进程后台当压力。
 *
 * TRIM_MEMORY_RUNNING_* 在 API 35+ 被标记 deprecated（新系统对多个历史 level
 * 已不再投递），这里仍显式处理：真实设备收到就按语义映射，收不到也不假设它
 * 一定发生。A3 需要按设备/API 记录实际交付情况。
 */
@Suppress("DEPRECATION")
fun reasonForTrimLevel(level: Int): MoePressureReason? = when (level) {
    ComponentCallbacks2.TRIM_MEMORY_RUNNING_CRITICAL -> MoePressureReason.RUNNING_CRITICAL
    ComponentCallbacks2.TRIM_MEMORY_RUNNING_LOW -> MoePressureReason.RUNNING_LOW
    ComponentCallbacks2.TRIM_MEMORY_UI_HIDDEN -> MoePressureReason.UI_HIDDEN
    // COMPLETE / BACKGROUND 表示进程进入后台，不是内存紧急；RUNNING_MODERATE
    // 太弱且新系统不保证投递，均明确跳过。
    else -> null
}

/**
 * Application 级压力入口：系统回调（主线程）只入队 + 唤醒 owner。
 *
 * owner 由 LlamaEngine 在模型加载成功后 attach、在 unload/destroy 前 detach。
 * attach/detach 与 offer 之间允许竞态：attach 前到达的请求由 beginEpoch 丢弃并计数，
 * 绝不在没有 context 或旧 context 上执行。
 */
object MoeMemoryPressure {
    /** 只允许把耗时的 native 工作排进自己的串行执行器，回调线程不做重活。 */
    interface Owner {
        /** 收到一条合并后的请求（可能在主线程调用）；不得在此做 context 操作。 */
        fun onPressureRequested(request: MoePressureRequest)
    }

    private val requests = MoePressureQueue()

    @Volatile
    private var owner: Owner? = null

    @Volatile
    private var ignoredLevels: Long = 0L

    @Volatile
    private var backgroundHints: Long = 0L

    val currentEpoch: Long get() = requests.currentEpoch

    /** 新的 context 生命周期开始；返回新 epoch。旧请求在此被丢弃。 */
    fun attach(newOwner: Owner): Long {
        val epoch = requests.beginEpoch()
        owner = newOwner
        // attach 与 callback 之间存在竞态：若已经有请求带着新 epoch 进来，补一次唤醒。
        requests.peekPending()?.let { newOwner.onPressureRequested(it) }
        return epoch
    }

    /** 停止接收并让 epoch 失效。已入队但未消费的请求不会再被执行。 */
    fun detach(oldOwner: Owner) {
        if (owner === oldOwner) {
            owner = null
        }
        requests.beginEpoch()
    }

    fun onTrimMemory(level: Int) {
        val reason = reasonForTrimLevel(level)
        if (reason == null) {
            ignoredLevels++
            return
        }
        if (!reason.actionable) {
            backgroundHints++
        }
        val merged = requests.offer(reason)
        owner?.onPressureRequested(merged)
    }

    fun onLowMemory() {
        val merged = requests.offer(MoePressureReason.ON_LOW_MEMORY)
        owner?.onPressureRequested(merged)
    }

    /** A3 注入入口的占位实现；A1 不自动触发。 */
    fun debugInject() {
        val merged = requests.offer(MoePressureReason.DEBUG_INJECT)
        owner?.onPressureRequested(merged)
    }

    fun takeIfCurrent(epoch: Long): MoePressureRequest? = requests.takeIfCurrent(epoch)

    fun requeue(request: MoePressureRequest) = requests.requeue(request)

    fun snapshot(): MoePressureSnapshot = requests.snapshot()

    fun ignoredTrimLevels(): Long = ignoredLevels

    fun backgroundHintCount(): Long = backgroundHints
}
