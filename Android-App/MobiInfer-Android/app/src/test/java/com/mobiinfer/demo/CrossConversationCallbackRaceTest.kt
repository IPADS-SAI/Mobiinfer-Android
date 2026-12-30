package com.mobiinfer.demo

import android.content.SharedPreferences
import androidx.appcompat.app.AppCompatActivity
import com.mobiinfer.demo.ui.home.ChatListUiPort
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import sun.misc.Unsafe

class CrossConversationCallbackRaceTest {

    @Test
    fun delayedDownloadCardActionsCannotCrossAReusedMessageId() {
        val model = ModelInfo.DEFAULT_MODEL
        val messages = mutableListOf<ChatMessage>()
        val port = FakeChatListPort()
        val removed = mutableListOf<Long>()
        val restoredDrafts = mutableListOf<Boolean>()
        val inputStates = mutableListOf<Boolean>()
        var focusRequests = 0
        var token = 0L

        val coordinator = InlineDownloadCoordinator(
            activity = allocateWithoutConstructor<AppCompatActivity>(),
            messages = messages,
            chatAdapter = port,
            selectedModelId = { model.id },
            nextMessageId = { 8L },
            removeMessage = { removed += it },
            scrollToBottom = {},
            enableInput = { inputStates += it },
            withDownloadNotification = { proceed -> proceed(true) },
            onRestorePendingDraft = { restoredDrafts += it },
            onDownloadCompleted = {},
            onFocusInput = { focusRequests++ },
            currentConversationToken = { token },
        )

        val conversationA = ChatMessage.ModelDownloadPrompt(8L, model.displayName)
        messages += conversationA
        installActiveCard(coordinator, id = conversationA.id, model = model)

        // A conversation switch or delete detaches the old card before the new
        // conversation can create its first card. Message ids intentionally
        // restart, so B receives the same id and equal visible fields.
        coordinator.detach()
        removed.clear()
        restoredDrafts.clear()
        inputStates.clear()
        focusRequests = 0
        messages.clear()
        val conversationB = ChatMessage.ModelDownloadPrompt(8L, model.displayName)
        messages += conversationB
        installActiveCard(coordinator, id = conversationB.id, model = model)

        assertFalse(ChatMessageDiffCallback().areContentsTheSame(conversationA, conversationB))
        assertFalse(messages.any { it === conversationA })
        assertTrue(messages.any { it === conversationB })

        // Deliver every action that a queued holder could have emitted from A.
        for (action in DownloadAction.values()) {
            coordinator.onAction(conversationA, action)
        }
        assertEquals(emptyList<Long>(), removed)
        assertEquals(emptyList<Boolean>(), restoredDrafts)
        assertEquals(emptyList<Boolean>(), inputStates)
        assertEquals(0, focusRequests)
        assertTrue(coordinator.hasActiveCard)

        // A generation change invalidates the currently displayed card too,
        // even before the adapter has bound any different rows or model id.
        token++
        for (action in DownloadAction.values()) {
            coordinator.onAction(conversationB, action)
        }
        assertTrue(removed.isEmpty())
        assertTrue(restoredDrafts.isEmpty())
        assertTrue(inputStates.isEmpty())
        assertEquals(0, focusRequests)
        assertTrue(coordinator.hasActiveCard)
        token--

        // The current card still has a non-empty production callback path. Its
        // cancellation must run exactly once and restore the pending draft.
        coordinator.onAction(conversationB, DownloadAction.CANCEL)
        assertEquals(listOf(8L), removed)
        assertEquals(listOf(true), restoredDrafts)
        assertEquals(listOf(true), inputStates)
        assertEquals(1, focusRequests)
        assertFalse(coordinator.hasActiveCard)
    }

    @Test
    fun detachedDownloadCardRejectsLateCancelAfterDeleteBeforeReplacement() {
        val model = ModelInfo.DEFAULT_MODEL
        val messages = mutableListOf<ChatMessage>()
        val port = FakeChatListPort()
        var callbackCount = 0
        val coordinator = InlineDownloadCoordinator(
            activity = allocateWithoutConstructor<AppCompatActivity>(),
            messages = messages,
            chatAdapter = port,
            selectedModelId = { model.id },
            nextMessageId = { 11L },
            removeMessage = { callbackCount++ },
            scrollToBottom = {},
            enableInput = { callbackCount++ },
            withDownloadNotification = { proceed -> proceed(true) },
            onRestorePendingDraft = { callbackCount++ },
            onDownloadCompleted = {},
            onFocusInput = { callbackCount++ },
        )

        val deleted = ChatMessage.ModelDownloadPrompt(11L, model.displayName)
        messages += deleted
        installActiveCard(coordinator, id = deleted.id, model = model)
        coordinator.detach()
        callbackCount = 0
        messages.clear()
        assertFalse(messages.any { it === deleted })

        for (action in DownloadAction.values()) {
            coordinator.onAction(deleted, action)
        }
        assertEquals(0, callbackCount)
        assertFalse(coordinator.hasActiveCard)
    }

    private fun installActiveCard(coordinator: InlineDownloadCoordinator, id: Long, model: ModelInfo) {
        val field = coordinator.javaClass.getDeclaredField("inlineDownload")
        field.isAccessible = true
        val cardClass = field.type
        val constructor = cardClass.getDeclaredConstructor(Long::class.javaPrimitiveType, ModelInfo::class.java)
        constructor.isAccessible = true
        field.set(coordinator, constructor.newInstance(id, model))
    }

    @Suppress("UNCHECKED_CAST")
    private inline fun <reified T> allocateWithoutConstructor(): T =
        unsafe.allocateInstance(T::class.java) as T

    private companion object {
        val unsafe: Unsafe by lazy {
            Unsafe::class.java.getDeclaredField("theUnsafe").apply { isAccessible = true }
                .get(null) as Unsafe
        }
    }
}

class PreferenceBoundsRedTeamTest {

    @Test
    fun imageGenerationPrefsConvergeToSliderGridAcrossCorruptRestores() {
        val globalModel = ModelInfo.AVAILABLE_MODELS.first { it.defaultSteps == null && it.defaultCfg == null }
        val modelOverride = ModelInfo.AVAILABLE_MODELS.first { it.defaultSteps != null && it.defaultCfg != null }
        val random = Sequence(0x5EED_95L)
        val rawSides = buildList {
            addAll(listOf(Int.MIN_VALUE, -1, 0, 255, 256, 287, 288, 513, 1023, 1024, Int.MAX_VALUE))
            repeat(128) { add(random.nextInt()) }
        }

        for (raw in rawSides) {
            val prefs = InMemoryPreferences()
            prefs.edit()
                .putInt(ModelPrefsStore.KEY_IMAGE_WIDTH, raw)
                .putInt(ModelPrefsStore.KEY_IMAGE_HEIGHT, raw)
                .apply()

            val width = ModelPrefsStore.getImageGenWidth(prefs)
            val height = ModelPrefsStore.getImageGenHeight(prefs)
            assertSide(width)
            assertSide(height)
            assertEquals(width, ModelPrefsStore.getImageGenWidth(prefs))
            assertEquals(height, ModelPrefsStore.getImageGenHeight(prefs))

            // Configuration recreation writes the already loaded values back
            // through the same production setters. A second restore must be
            // identical and must never reintroduce the old off-grid value.
            ModelPrefsStore.setImageGenWidth(prefs, raw)
            ModelPrefsStore.setImageGenHeight(prefs, raw)
            assertEquals(width, prefs.getInt(ModelPrefsStore.KEY_IMAGE_WIDTH, -1))
            assertEquals(height, prefs.getInt(ModelPrefsStore.KEY_IMAGE_HEIGHT, -1))
            assertEquals(width, ModelPrefsStore.getImageGenWidth(prefs))
            assertEquals(height, ModelPrefsStore.getImageGenHeight(prefs))
        }

        val rawSteps = listOf(Int.MIN_VALUE, -1, 0, 3, 4, 5, 27, 50, 51, Int.MAX_VALUE) +
            List(128) { random.nextInt() }
        for (raw in rawSteps) {
            val prefs = InMemoryPreferences()
            prefs.edit().putInt(ModelPrefsStore.KEY_IMAGE_STEPS, raw).apply()
            val steps = ModelPrefsStore.getImageGenSteps(prefs, globalModel)
            assertTrue(steps in ModelPrefsStore.MIN_IMAGE_GEN_STEPS..ModelPrefsStore.MAX_IMAGE_GEN_STEPS)
            assertEquals(steps, ModelPrefsStore.getImageGenSteps(prefs, globalModel))
            ModelPrefsStore.setImageGenSteps(prefs, globalModel, raw)
            assertEquals(steps, ModelPrefsStore.getImageGenSteps(prefs, globalModel))
        }

        for (raw in rawSteps) {
            val prefs = InMemoryPreferences()
            val key = "${ModelPrefsStore.KEY_IMAGE_STEPS}.${modelOverride.id}"
            prefs.edit()
                .putBoolean("$key.custom", true)
                .putInt(key, raw)
                .apply()
            val steps = ModelPrefsStore.getImageGenSteps(prefs, modelOverride)
            assertTrue(steps in ModelPrefsStore.MIN_IMAGE_GEN_STEPS..ModelPrefsStore.MAX_IMAGE_GEN_STEPS)
            assertEquals(steps, ModelPrefsStore.getImageGenSteps(prefs, modelOverride))
            ModelPrefsStore.setImageGenSteps(prefs, modelOverride, raw)
            assertEquals(steps, ModelPrefsStore.getImageGenSteps(prefs, modelOverride))
        }
    }

    @Test
    fun imageCfgPrefsRecoverNonFiniteAndExtremeValuesBeforeSliderAssignment() {
        val globalModel = ModelInfo.AVAILABLE_MODELS.first { it.defaultCfg == null }
        val modelOverride = ModelInfo.AVAILABLE_MODELS.first { it.defaultCfg != null }
        val values = listOf(
            Float.NaN,
            Float.NEGATIVE_INFINITY,
            -Float.MAX_VALUE,
            -1f,
            0f,
            1f,
            1.04f,
            4.26f,
            9.96f,
            10f,
            Float.MAX_VALUE,
            Float.POSITIVE_INFINITY,
        )

        for (raw in values) {
            val prefs = InMemoryPreferences()
            prefs.edit().putFloat(ModelPrefsStore.KEY_IMAGE_CFG, raw).apply()
            val loaded = ModelPrefsStore.getImageGenCfg(prefs, globalModel)
            assertCfg(loaded)
            assertEquals(loaded, ModelPrefsStore.getImageGenCfg(prefs, globalModel), 0f)
            ModelPrefsStore.setImageGenCfg(prefs, globalModel, raw)
            assertCfg(ModelPrefsStore.getImageGenCfg(prefs, globalModel))
        }

        for (raw in values) {
            val prefs = InMemoryPreferences()
            val key = "${ModelPrefsStore.KEY_IMAGE_CFG}.${modelOverride.id}"
            prefs.edit()
                .putBoolean("$key.custom", true)
                .putFloat(key, raw)
                .apply()
            val loaded = ModelPrefsStore.getImageGenCfg(prefs, modelOverride)
            assertCfg(loaded)
            assertEquals(loaded, ModelPrefsStore.getImageGenCfg(prefs, modelOverride), 0f)
            ModelPrefsStore.setImageGenCfg(prefs, modelOverride, raw)
            assertCfg(ModelPrefsStore.getImageGenCfg(prefs, modelOverride))
        }
    }

    @Test
    fun memoryBudgetPrefsAndSliderSpecStayValidForInvalidBoundsAndValues() {
        val random = Sequence(0xB0A0_0095L)
        val maxValues = listOf(Int.MIN_VALUE, -1, 0, 3000, 3799, 3800, 3850, 4900, 12800, Int.MAX_VALUE) +
            List(128) { random.nextInt() }
        val currentValues = listOf(Int.MIN_VALUE, -1, 0, 3799, 3800, 3850, 4050, 10200, 12800, Int.MAX_VALUE) +
            List(128) { random.nextInt() }

        for (maxMb in maxValues) {
            for (currentMb in currentValues.take(17)) {
                val spec = ModelPrefsStore.computeMemoryBudgetSliderSpec(maxMb, currentMb)
                assertTrue(spec.valueFromGb.isFinite())
                assertTrue(spec.valueToGb.isFinite())
                assertTrue(spec.valueGb.isFinite())
                assertTrue(spec.valueFromGb < spec.valueToGb)
                assertTrue(spec.stepSizeGb > 0f)
                assertTrue(spec.valueGb in spec.valueFromGb..spec.valueToGb)
                assertEquals(
                    0,
                    ((spec.displayBudgetMb - ModelPrefsStore.MIN_MEMORY_BUDGET_MB) %
                        ModelPrefsStore.MEMORY_BUDGET_STEP_MB),
                )
                if (spec.enabled) {
                    assertTrue(spec.displayBudgetMb <= spec.maxBudgetMb)
                } else {
                    assertEquals(ModelPrefsStore.MIN_MEMORY_BUDGET_MB, spec.displayBudgetMb)
                    assertEquals(ModelPrefsStore.MIN_MEMORY_BUDGET_MB, spec.maxBudgetMb)
                }
            }
        }

        for (maxMb in listOf(3800, 4900, 8900, 12800, 24000)) {
            for (stored in currentValues) {
                val prefs = InMemoryPreferences()
                prefs.edit().putInt(ModelPrefsStore.KEY_MEMORY_BUDGET_MB, stored).apply()
                val loaded = ModelPrefsStore.getMemoryBudgetMb(prefs, maxMb)
                assertTrue(loaded >= ModelPrefsStore.MIN_MEMORY_BUDGET_MB)
                assertEquals(0, loaded % ModelPrefsStore.MEMORY_BUDGET_STEP_MB)
                assertEquals(loaded, ModelPrefsStore.getMemoryBudgetMb(prefs, maxMb))
            }
        }
    }

    private fun assertSide(value: Int) {
        assertTrue(value in ModelPrefsStore.MIN_IMAGE_GEN_SIDE..ModelPrefsStore.MAX_IMAGE_GEN_SIDE)
        assertEquals(
            0,
            (value - ModelPrefsStore.MIN_IMAGE_GEN_SIDE) % ModelPrefsStore.IMAGE_GEN_SIDE_STEP,
        )
    }

    private fun assertCfg(value: Float) {
        assertTrue(value.isFinite())
        assertTrue(value in ModelPrefsStore.MIN_IMAGE_GEN_CFG..ModelPrefsStore.MAX_IMAGE_GEN_CFG)
        assertEquals(value, (value * 10).toInt() / 10f, 0f)
    }

    private class Sequence(seed: Long) {
        private var state = seed

        fun nextInt(): Int {
            state = state * 6364136223846793005L + 1442695040888963407L
            return (state ushr 32).toInt()
        }
    }

    private class InMemoryPreferences : SharedPreferences {
        private val values = LinkedHashMap<String, Any?>()

        override fun getAll(): MutableMap<String, *> = LinkedHashMap(values)
        override fun getString(key: String?, defValue: String?): String? = values[key] as? String ?: defValue
        @Suppress("UNCHECKED_CAST")
        override fun getStringSet(key: String?, defValues: MutableSet<String>?): MutableSet<String>? =
            values[key] as? MutableSet<String> ?: defValues
        override fun getInt(key: String?, defValue: Int): Int = values[key] as? Int ?: defValue
        override fun getLong(key: String?, defValue: Long): Long = values[key] as? Long ?: defValue
        override fun getFloat(key: String?, defValue: Float): Float = values[key] as? Float ?: defValue
        override fun getBoolean(key: String?, defValue: Boolean): Boolean = values[key] as? Boolean ?: defValue
        override fun contains(key: String?): Boolean = key != null && values.containsKey(key)
        override fun edit(): SharedPreferences.Editor = Editor()
        override fun registerOnSharedPreferenceChangeListener(listener: SharedPreferences.OnSharedPreferenceChangeListener?) = Unit
        override fun unregisterOnSharedPreferenceChangeListener(listener: SharedPreferences.OnSharedPreferenceChangeListener?) = Unit

        private inner class Editor : SharedPreferences.Editor {
            private val updates = LinkedHashMap<String, Any?>()
            private val removals = LinkedHashSet<String>()

            override fun putString(key: String?, value: String?): SharedPreferences.Editor = apply {
                if (key != null) if (value == null) removals += key else updates[key] = value
            }
            override fun putStringSet(key: String?, value: MutableSet<String>?): SharedPreferences.Editor = apply {
                if (key != null) if (value == null) removals += key else updates[key] = LinkedHashSet(value)
            }
            override fun putInt(key: String?, value: Int): SharedPreferences.Editor = apply { if (key != null) updates[key] = value }
            override fun putLong(key: String?, value: Long): SharedPreferences.Editor = apply { if (key != null) updates[key] = value }
            override fun putFloat(key: String?, value: Float): SharedPreferences.Editor = apply { if (key != null) updates[key] = value }
            override fun putBoolean(key: String?, value: Boolean): SharedPreferences.Editor = apply { if (key != null) updates[key] = value }
            override fun remove(key: String?): SharedPreferences.Editor = apply { if (key != null) removals += key }
            override fun clear(): SharedPreferences.Editor = apply { values.clear(); updates.clear(); removals.clear() }
            override fun commit(): Boolean { apply(); return true }
            override fun apply() {
                removals.forEach(values::remove)
                values.putAll(updates)
            }
        }
    }
}

private class FakeChatListPort : ChatListUiPort {
    override val currentList: List<ChatMessage> = emptyList()
    override val itemCount: Int = 0
    override fun submitList(list: List<ChatMessage>, commit: (() -> Unit)?) { commit?.invoke() }
    override fun notifyItemChanged(position: Int) = Unit
    override fun setActiveAiMessage(id: Long) = Unit
    override fun clearActiveAiMessage() = Unit
    override fun updateStreamingText(id: Long, text: String) = Unit
    override fun showPendingReply(id: Long, waiting: Boolean) = Unit
    override fun updatePrefillStatus(id: Long, status: String?) = Unit
    override fun setActiveDownload(id: Long) = Unit
    override fun clearActiveDownload() = Unit
    override fun updateDownloadProgress(id: Long, fraction: Float, status: String?) = Unit
    override fun updateImageItem(item: ChatMessage.ImageResult, allMessages: List<ChatMessage>?) = Unit
    override fun refreshImageReseedActions() = Unit
}
