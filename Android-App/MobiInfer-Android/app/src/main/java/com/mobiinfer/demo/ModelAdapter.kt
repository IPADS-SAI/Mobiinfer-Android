package com.mobiinfer.demo

import android.content.res.ColorStateList
import android.graphics.Typeface
import android.view.LayoutInflater
import android.view.View
import android.view.ViewGroup
import android.widget.ImageView
import android.widget.TextView
import android.widget.Toast
import androidx.core.content.ContextCompat
import androidx.core.view.AccessibilityDelegateCompat
import androidx.core.view.ViewCompat
import androidx.core.view.accessibility.AccessibilityNodeInfoCompat
import androidx.recyclerview.widget.RecyclerView
import com.google.android.material.button.MaterialButton
import com.google.android.material.card.MaterialCardView
import com.google.android.material.chip.Chip
import com.google.android.material.chip.ChipGroup
import com.google.android.material.progressindicator.LinearProgressIndicator

enum class ModelRowState { NOT_DOWNLOADED, DOWNLOADING, PAUSED, READY, UPDATE_AVAILABLE, MOVING }

data class ModelRowUi(
    val state: ModelRowState = ModelRowState.NOT_DOWNLOADED,
    val fraction: Float = 0f,
    val message: String? = null,
    /** True when this model is the one currently loaded in the engine. */
    val running: Boolean = false
)

class ModelAdapter(
    models: List<ModelInfo>,
    selectedModelId: String,
    private val onModelSelected: (ModelInfo) -> Unit,
    private val onDownload: (ModelInfo) -> Unit,
    private val onPause: (ModelInfo) -> Unit,
    private val onResume: (ModelInfo) -> Unit,
    private val onDelete: (ModelInfo) -> Unit,
    private val onMoveExternal: (ModelInfo) -> Unit = {},
    private val onToggleUncensored: (ModelInfo, Boolean) -> Unit = { _, _ -> },
) : RecyclerView.Adapter<ModelAdapter.ViewHolder>() {

    companion object {
        private const val PAYLOAD_UNCENSORED_STATE = "uncensored_state"
    }

    private var families: List<ModelFamilyGroup> = emptyList()
    private val familyIndexByModelId = HashMap<String, Int>()
    private val userPinnedTierByFamily = HashMap<String, String>()
    private var currentSelectedId = selectedModelId
    private val states = mutableMapOf<String, ModelRowUi>()
    private var activeBackend: RuntimeBackend? = null
    private val residualAdapterStates = HashMap<String, ResidualAdapterFamilyUi>()
    private var progressHolder: ViewHolder? = null
    private var progressModelId: String? = null

    init {
        rebuildFamilies(models)
    }

    class ViewHolder(val card: MaterialCardView) : RecyclerView.ViewHolder(card) {
        val tvName: TextView = itemView.findViewById(R.id.tv_model_name)
        val tvBackendBadge: TextView = itemView.findViewById(R.id.tv_backend_badge)
        val tvDesc: TextView = itemView.findViewById(R.id.tv_model_desc)
        val chipGroupTiers: ChipGroup = itemView.findViewById(R.id.chip_group_tiers)
        val tvState: TextView = itemView.findViewById(R.id.tv_model_state)
        val ivSelected: ImageView = itemView.findViewById(R.id.iv_selected)
        val tvRunning: TextView = itemView.findViewById(R.id.tv_running)
        val tvSize: TextView = itemView.findViewById(R.id.tv_model_size)
        val progress: LinearProgressIndicator = itemView.findViewById(R.id.progress_model)
        val btnDownload: MaterialButton = itemView.findViewById(R.id.btn_model_download)
        val btnPause: MaterialButton = itemView.findViewById(R.id.btn_model_pause)
        val btnResume: MaterialButton = itemView.findViewById(R.id.btn_model_resume)
        val btnDelete: MaterialButton = itemView.findViewById(R.id.btn_model_delete)
        val btnMove: MaterialButton = itemView.findViewById(R.id.btn_model_move)
        var boundModelId: String? = null
        var activeUncensoredContainer: View? = null
        var activeUncensoredLabel: TextView? = null
        var activeUncensoredTrack: View? = null
        var activeUncensoredThumb: View? = null
        var lastUncensoredFamilyKey: String? = null
        var lastUncensoredState: UncensoredPillVisualState? = null
    }

    override fun onCreateViewHolder(parent: ViewGroup, viewType: Int): ViewHolder {
        val view = LayoutInflater.from(parent.context)
            .inflate(R.layout.item_model_card, parent, false) as MaterialCardView
        return ViewHolder(view)
    }

    override fun onBindViewHolder(holder: ViewHolder, position: Int, payloads: MutableList<Any>) {
        if (payloads.isNotEmpty() && payloads.all { it == PAYLOAD_UNCENSORED_STATE }) {
            val group = families[position]
            val activeTier = ModelFamilyGroup.resolveActiveTier(
                group = group,
                pinnedTierId = userPinnedTierByFamily[group.familyId],
                selectedModelId = currentSelectedId,
                states = states,
            )
            val ui = states[activeTier.id] ?: ModelRowUi()
            val pillState = ModelCardUncensoredState.resolveVisualState(
                model = activeTier,
                backend = activeBackend,
                rowState = ui.state,
                familyStates = residualAdapterStates,
            )
            val container = holder.activeUncensoredContainer
            val label = holder.activeUncensoredLabel
            val track = holder.activeUncensoredTrack
            val thumb = holder.activeUncensoredThumb
            if (container != null &&
                label != null &&
                track != null &&
                thumb != null &&
                container.parent === holder.chipGroupTiers &&
                holder.boundModelId == activeTier.id &&
                pillState != UncensoredPillVisualState.HIDDEN
            ) {
                bindUncensoredMiniSwitchViews(
                    holder = holder,
                    container = container,
                    label = label,
                    track = track,
                    thumb = thumb,
                    group = group,
                    activeTier = activeTier,
                    pillState = pillState,
                    isInPlace = true,
                )
                return
            }
        }
        onBindViewHolder(holder, position)
    }

    override fun onBindViewHolder(holder: ViewHolder, position: Int) {
        val group = families[position]
        val activeTier = ModelFamilyGroup.resolveActiveTier(
            group = group,
            pinnedTierId = userPinnedTierByFamily[group.familyId],
            selectedModelId = currentSelectedId,
            states = states,
        )
        val ui = states[activeTier.id] ?: ModelRowUi()
        val ctx = holder.itemView.context
        val density = ctx.resources.displayMetrics.density

        holder.boundModelId = activeTier.id
        holder.tvName.text = group.title
        val badge = group.backendBadge
        if (badge != null) {
            holder.tvBackendBadge.text = badge
            holder.tvBackendBadge.visibility = View.VISIBLE
        } else {
            holder.tvBackendBadge.visibility = View.GONE
        }
        holder.tvDesc.text = activeTier.getDescription(ctx)

        val pillState = ModelCardUncensoredState.resolveVisualState(
            model = activeTier,
            backend = activeBackend,
            rowState = ui.state,
            familyStates = residualAdapterStates,
        )
        bindTierChips(holder, group, activeTier, pillState)

        val isSelected = activeTier.id == currentSelectedId
        holder.card.isSelected = isSelected
        val bgColor = ContextCompat.getColor(
            ctx,
            if (isSelected) R.color.settings_card_selected_surface else R.color.settings_card_surface,
        )
        val strokeColor = ContextCompat.getColor(
            ctx,
            if (isSelected) R.color.primary else R.color.settings_card_stroke,
        )
        holder.card.setCardBackgroundColor(bgColor)
        holder.card.strokeColor = strokeColor
        holder.card.strokeWidth = ((if (isSelected) 1.5f else 1f) * density).toInt().coerceAtLeast(1)
        holder.ivSelected.setImageResource(
            if (isSelected) R.drawable.ic_radio_on else R.drawable.ic_radio_off
        )
        holder.tvRunning.visibility = if (ui.running) View.VISIBLE else View.GONE
        val sizeLabel = ModelInfo.formatApproxStorageSize(activeTier.installedBytes)
        if (sizeLabel != null) {
            holder.tvSize.text = sizeLabel
            holder.tvSize.visibility = View.VISIBLE
        } else {
            holder.tvSize.visibility = View.GONE
        }

        val showProgress = !activeTier.retired &&
            (ui.state == ModelRowState.DOWNLOADING || ui.state == ModelRowState.PAUSED ||
                ui.state == ModelRowState.MOVING)
        holder.progress.visibility = if (showProgress) View.VISIBLE else View.GONE
        if (showProgress) {
            holder.progress.isIndeterminate = false
            holder.progress.setProgressCompat((ui.fraction * 100f).toInt().coerceIn(0, 100), false)
        }

        if (activeTier.retired) {
            holder.tvState.visibility = View.VISIBLE
            holder.tvState.text = if (ui.state == ModelRowState.READY) {
                ctx.getString(R.string.model_retired_ready_state)
            } else {
                ctx.getString(R.string.model_retired_incomplete_state)
            }
            holder.btnDownload.visibility = View.GONE
            holder.btnPause.visibility = View.GONE
            holder.btnResume.visibility = View.GONE
            holder.btnDelete.visibility = View.VISIBLE
            holder.btnMove.visibility = View.GONE
        } else {
            when (ui.state) {
                ModelRowState.NOT_DOWNLOADED -> {
                    holder.tvState.text = ""
                    holder.tvState.visibility = View.INVISIBLE
                    holder.btnDownload.setText(R.string.model_download_confirm)
                    holder.btnDownload.visibility = View.VISIBLE
                    holder.btnPause.visibility = View.GONE
                    holder.btnResume.visibility = View.GONE
                    holder.btnDelete.visibility = View.GONE
                    holder.btnMove.visibility = View.GONE
                }
                ModelRowState.DOWNLOADING -> {
                    holder.tvState.visibility = View.VISIBLE
                    holder.tvState.text = ui.message ?: ctx.getString(R.string.status_downloading)
                    holder.btnDownload.visibility = View.GONE
                    holder.btnPause.visibility = View.VISIBLE
                    holder.btnResume.visibility = View.GONE
                    holder.btnDelete.visibility = View.GONE
                    holder.btnMove.visibility = View.GONE
                }
                ModelRowState.PAUSED -> {
                    holder.tvState.visibility = View.VISIBLE
                    holder.tvState.text = ui.message ?: ctx.getString(
                        R.string.model_paused_progress,
                        (ui.fraction * 100f).toInt().coerceIn(0, 100)
                    )
                    holder.btnDownload.visibility = View.GONE
                    holder.btnPause.visibility = View.GONE
                    holder.btnResume.visibility = View.VISIBLE
                    holder.btnDelete.visibility = View.VISIBLE
                    holder.btnMove.visibility = View.GONE
                }
                ModelRowState.READY -> {
                    holder.tvState.visibility = View.VISIBLE
                    holder.tvState.text = ctx.getString(R.string.model_ready_state)
                    holder.btnDownload.visibility = View.GONE
                    holder.btnPause.visibility = View.GONE
                    holder.btnResume.visibility = View.GONE
                    holder.btnDelete.visibility = View.VISIBLE
                    holder.btnMove.visibility = View.VISIBLE
                }
                ModelRowState.UPDATE_AVAILABLE -> {
                    holder.tvState.visibility = View.VISIBLE
                    holder.tvState.text = ctx.getString(R.string.model_update_available_state)
                    holder.btnDownload.setText(R.string.model_update_confirm)
                    holder.btnDownload.visibility = View.VISIBLE
                    holder.btnPause.visibility = View.GONE
                    holder.btnResume.visibility = View.GONE
                    holder.btnDelete.visibility = View.VISIBLE
                    holder.btnMove.visibility = View.GONE
                }
                ModelRowState.MOVING -> {
                    holder.tvState.visibility = View.VISIBLE
                    holder.tvState.text = ui.message ?: ctx.getString(R.string.move_external_moving)
                    holder.btnDownload.visibility = View.GONE
                    holder.btnPause.visibility = View.GONE
                    holder.btnResume.visibility = View.GONE
                    holder.btnDelete.visibility = View.GONE
                    holder.btnMove.visibility = View.GONE
                }
            }
        }

        if (!activeTier.retired && ui.state == ModelRowState.DOWNLOADING && ui.message == null) {
            holder.tvState.text = ctx.getString(R.string.status_downloading)
        }

        holder.itemView.setOnClickListener {
            val clickedPos = holder.bindingAdapterPosition
            if (clickedPos == RecyclerView.NO_POSITION) return@setOnClickListener
            if (ui.state == ModelRowState.MOVING) return@setOnClickListener
            if (activeTier.retired && ui.state != ModelRowState.READY) {
                onModelSelected(activeTier)
                return@setOnClickListener
            }
            if (activeTier.id != currentSelectedId) {
                val oldFamilyIdx = familyIndexOf(currentSelectedId)
                currentSelectedId = activeTier.id
                userPinnedTierByFamily[group.familyId] = activeTier.id
                if (oldFamilyIdx >= 0 && oldFamilyIdx != clickedPos) {
                    notifyItemChanged(oldFamilyIdx)
                }
                notifyItemChanged(clickedPos)
                onModelSelected(activeTier)
            }
        }

        holder.btnDownload.setOnClickListener { onDownload(activeTier) }
        holder.btnPause.setOnClickListener { onPause(activeTier) }
        holder.btnResume.setOnClickListener { onResume(activeTier) }
        holder.btnDelete.setOnClickListener { onDelete(activeTier) }
        holder.btnMove.setOnClickListener { onMoveExternal(activeTier) }

        if (activeTier.id == progressModelId) {
            progressHolder = holder
        } else if (progressHolder === holder) {
            progressHolder = null
        }
    }

    private fun thumbOffsetPx(state: UncensoredPillVisualState, density: Float): Float = when (state) {
        UncensoredPillVisualState.ON -> 14f * density
        UncensoredPillVisualState.LOADING -> 7f * density
        UncensoredPillVisualState.OFF,
        UncensoredPillVisualState.DISABLED_NOT_DOWNLOADED,
        UncensoredPillVisualState.HIDDEN -> 0f
    }

    private fun isAnimatableUncensoredState(state: UncensoredPillVisualState): Boolean =
        state == UncensoredPillVisualState.OFF ||
            state == UncensoredPillVisualState.LOADING ||
            state == UncensoredPillVisualState.ON

    private fun appendUncensoredMiniSwitch(
        holder: ViewHolder,
        chipGroup: ChipGroup,
        group: ModelFamilyGroup,
        activeTier: ModelInfo,
        pillState: UncensoredPillVisualState,
    ) {
        val ctx = holder.itemView.context
        val container = LayoutInflater.from(ctx)
            .inflate(R.layout.view_uncensored_mini_switch, chipGroup, false)
        val label: TextView = container.findViewById(R.id.tv_model_uncensored_label)
        val track: View = container.findViewById(R.id.mini_switch_uncensored_track)
        val thumb: View = container.findViewById(R.id.mini_switch_uncensored_thumb)
        holder.activeUncensoredContainer = container
        holder.activeUncensoredLabel = label
        holder.activeUncensoredTrack = track
        holder.activeUncensoredThumb = thumb

        bindUncensoredMiniSwitchViews(
            holder = holder,
            container = container,
            label = label,
            track = track,
            thumb = thumb,
            group = group,
            activeTier = activeTier,
            pillState = pillState,
            isInPlace = false,
        )

        chipGroup.addView(container)
    }

    private fun bindUncensoredMiniSwitchViews(
        holder: ViewHolder,
        container: View,
        label: TextView,
        track: View,
        thumb: View,
        group: ModelFamilyGroup,
        activeTier: ModelInfo,
        pillState: UncensoredPillVisualState,
        isInPlace: Boolean,
    ) {
        val ctx = holder.itemView.context
        val density = ctx.resources.displayMetrics.density
        thumb.animate().cancel()

        val familyKey = ResidualAdapterManager.adapterForModelId(activeTier.id)?.key
        val prevState = holder.lastUncensoredState
        val animateFromState = if (familyKey != null &&
            holder.lastUncensoredFamilyKey == familyKey &&
            prevState != null &&
            isAnimatableUncensoredState(prevState) &&
            isAnimatableUncensoredState(pillState) &&
            prevState != pillState
        ) {
            prevState
        } else {
            null
        }
        holder.lastUncensoredFamilyKey = familyKey
        holder.lastUncensoredState = pillState

        fun moveThumb(targetState: UncensoredPillVisualState) {
            val targetX = thumbOffsetPx(targetState, density)
            if (animateFromState != null) {
                if (!isInPlace) {
                    thumb.translationX = thumbOffsetPx(animateFromState, density)
                }
                thumb.animate().translationX(targetX).setDuration(140L).start()
            } else {
                thumb.translationX = targetX
            }
        }

        // Keep label text invariant ("无限制" / "Uncensored") across all states so
        // FlowLayout / ChipGroup width never changes and cards never reflow/jitter.
        val targetLabel = ctx.getString(R.string.model_uncensored_label)
        if (label.text?.toString() != targetLabel) {
            label.text = targetLabel
        }
        container.contentDescription = "${group.title} $targetLabel"
        val isChecked = pillState == UncensoredPillVisualState.ON
        ViewCompat.setAccessibilityDelegate(container, object : AccessibilityDelegateCompat() {
            override fun onInitializeAccessibilityNodeInfo(host: View, info: AccessibilityNodeInfoCompat) {
                super.onInitializeAccessibilityNodeInfo(host, info)
                info.className = android.widget.Switch::class.java.name
                info.isCheckable = true
                info.isChecked = isChecked
            }
        })

        when (pillState) {
            UncensoredPillVisualState.DISABLED_NOT_DOWNLOADED -> {
                container.isEnabled = true
                container.alpha = 0.45f
                label.setTextColor(ContextCompat.getColor(ctx, R.color.settings_text_secondary))
                ViewCompat.setBackgroundTintList(
                    track,
                    ColorStateList.valueOf(ContextCompat.getColor(ctx, R.color.settings_mini_switch_track_off))
                )
                moveThumb(UncensoredPillVisualState.DISABLED_NOT_DOWNLOADED)
                ViewCompat.setStateDescription(
                    container,
                    ctx.getString(R.string.model_uncensored_download_first_toast)
                )
                container.setOnClickListener {
                    Toast.makeText(
                        ctx,
                        R.string.model_uncensored_download_first_toast,
                        Toast.LENGTH_SHORT
                    ).show()
                }
            }
            UncensoredPillVisualState.OFF -> {
                container.isEnabled = true
                container.alpha = 1f
                label.setTextColor(ContextCompat.getColor(ctx, R.color.settings_text_secondary))
                ViewCompat.setBackgroundTintList(
                    track,
                    ColorStateList.valueOf(ContextCompat.getColor(ctx, R.color.settings_mini_switch_track_off))
                )
                moveThumb(UncensoredPillVisualState.OFF)
                ViewCompat.setStateDescription(container, ctx.getString(R.string.model_uncensored_state_off))
                container.setOnClickListener {
                    onToggleUncensored(activeTier, true)
                }
            }
            UncensoredPillVisualState.LOADING -> {
                container.isEnabled = false
                container.alpha = 0.65f
                label.setTextColor(ContextCompat.getColor(ctx, R.color.settings_text_secondary))
                ViewCompat.setBackgroundTintList(
                    track,
                    ColorStateList.valueOf(ContextCompat.getColor(ctx, R.color.settings_mini_switch_track_loading))
                )
                moveThumb(UncensoredPillVisualState.LOADING)
                ViewCompat.setStateDescription(container, ctx.getString(R.string.model_uncensored_loading))
                container.setOnClickListener {}
            }
            UncensoredPillVisualState.ON -> {
                container.isEnabled = true
                container.alpha = 1f
                label.setTextColor(ContextCompat.getColor(ctx, R.color.settings_uncensored_on_text))
                ViewCompat.setBackgroundTintList(
                    track,
                    ColorStateList.valueOf(ContextCompat.getColor(ctx, R.color.primary))
                )
                moveThumb(UncensoredPillVisualState.ON)
                ViewCompat.setStateDescription(container, ctx.getString(R.string.model_uncensored_state_on))
                container.setOnClickListener {
                    onToggleUncensored(activeTier, false)
                }
            }
            UncensoredPillVisualState.HIDDEN -> return
        }
    }

    private fun bindTierChips(
        holder: ViewHolder,
        group: ModelFamilyGroup,
        activeTier: ModelInfo,
        pillState: UncensoredPillVisualState,
    ) {
        val chipGroup = holder.chipGroupTiers
        holder.activeUncensoredThumb?.animate()?.cancel()
        holder.activeUncensoredContainer = null
        holder.activeUncensoredLabel = null
        holder.activeUncensoredTrack = null
        holder.activeUncensoredThumb = null
        chipGroup.removeAllViews()

        if (!ModelCardUncensoredState.shouldShowTierChipGroup(group.isMultiTier, pillState)) {
            chipGroup.visibility = View.GONE
            holder.lastUncensoredFamilyKey = null
            holder.lastUncensoredState = UncensoredPillVisualState.HIDDEN
            return
        }
        chipGroup.visibility = View.VISIBLE

        if (group.isMultiTier) {
            val ctx = holder.itemView.context
            val density = ctx.resources.displayMetrics.density
            val activeBg = ColorStateList.valueOf(ContextCompat.getColor(ctx, R.color.primary_container))
            val activeText = ContextCompat.getColor(ctx, R.color.settings_uncensored_on_text)
            val activeStroke = ColorStateList.valueOf(ContextCompat.getColor(ctx, R.color.primary))
            val inactiveBg = ColorStateList.valueOf(ContextCompat.getColor(ctx, R.color.settings_card_surface))
            val inactiveText = ContextCompat.getColor(ctx, R.color.settings_text_secondary)
            val inactiveStroke = ColorStateList.valueOf(ContextCompat.getColor(ctx, R.color.settings_chip_stroke))

            for (tier in group.tiers) {
                val tierState = states[tier.id]?.state ?: ModelRowState.NOT_DOWNLOADED
                val baseLabel = ModelFamilyGroup.resolveTierLabel(ctx, tier)
                val isActive = tier.id == activeTier.id

                val chip = Chip(ctx).apply {
                    text = ModelFamilyGroup.formatChipLabel(baseLabel, tierState)
                    textSize = 11.5f
                    isCheckable = false
                    isCloseIconVisible = false
                    setEnsureMinTouchTargetSize(false)
                    includeFontPadding = false
                    chipMinHeight = kotlin.math.round(32f * density)
                    shapeAppearanceModel = shapeAppearanceModel.toBuilder()
                        .setAllCornerSizes(9f * density)
                        .build()
                    chipStartPadding = 9f * density
                    chipEndPadding = 9f * density
                    textStartPadding = 2f * density
                    textEndPadding = 2f * density
                    if (isActive) {
                        chipBackgroundColor = activeBg
                        setTextColor(activeText)
                        chipStrokeColor = activeStroke
                        chipStrokeWidth = kotlin.math.round(1.2f * density).coerceAtLeast(1f)
                        setTypeface(typeface, Typeface.BOLD)
                    } else {
                        chipBackgroundColor = inactiveBg
                        setTextColor(inactiveText)
                        chipStrokeColor = inactiveStroke
                        chipStrokeWidth = kotlin.math.round(1f * density).coerceAtLeast(1f)
                        setTypeface(null, Typeface.NORMAL)
                    }
                    setOnClickListener {
                        val clickedPos = holder.bindingAdapterPosition
                        if (clickedPos == RecyclerView.NO_POSITION) return@setOnClickListener
                        val clickedState = states[tier.id]?.state ?: ModelRowState.NOT_DOWNLOADED
                        userPinnedTierByFamily[group.familyId] = tier.id
                        val isInstalled = clickedState == ModelRowState.READY ||
                            clickedState == ModelRowState.UPDATE_AVAILABLE
                        if (isInstalled && tier.id != currentSelectedId) {
                            val oldFamilyIdx = familyIndexOf(currentSelectedId)
                            currentSelectedId = tier.id
                            if (oldFamilyIdx >= 0 && oldFamilyIdx != clickedPos) {
                                notifyItemChanged(oldFamilyIdx)
                            }
                            notifyItemChanged(clickedPos)
                            onModelSelected(tier)
                        } else if (tier.id != activeTier.id) {
                            notifyItemChanged(clickedPos)
                        }
                    }
                }
                chipGroup.addView(chip)
            }
        }

        if (pillState != UncensoredPillVisualState.HIDDEN) {
            appendUncensoredMiniSwitch(holder, chipGroup, group, activeTier, pillState)
        } else {
            holder.lastUncensoredFamilyKey = null
            holder.lastUncensoredState = UncensoredPillVisualState.HIDDEN
        }
    }

    override fun onViewRecycled(holder: ViewHolder) {
        if (holder === progressHolder) progressHolder = null
        holder.activeUncensoredThumb?.animate()?.cancel()
        holder.activeUncensoredContainer = null
        holder.activeUncensoredLabel = null
        holder.activeUncensoredTrack = null
        holder.activeUncensoredThumb = null
        holder.boundModelId = null
        holder.lastUncensoredFamilyKey = null
        holder.lastUncensoredState = null
    }

    override fun getItemCount(): Int = families.size

    fun setActiveBackend(backend: RuntimeBackend?) {
        if (activeBackend == backend) return
        activeBackend = backend
        notifyDataSetChanged()
    }

    fun setResidualAdapterStates(statesByFamily: Map<String, ResidualAdapterFamilyUi>) {
        if (residualAdapterStates == statesByFamily) return
        val changedFamilies = HashSet<String>()
        for (key in residualAdapterStates.keys) {
            if (residualAdapterStates[key] != statesByFamily[key]) {
                changedFamilies.add(key)
            }
        }
        for (key in statesByFamily.keys) {
            if (residualAdapterStates[key] != statesByFamily[key]) {
                changedFamilies.add(key)
            }
        }
        residualAdapterStates.clear()
        residualAdapterStates.putAll(statesByFamily)
        families.forEachIndexed { index, group ->
            if (group.tiers.any { ResidualAdapterManager.adapterForModelId(it.id)?.key in changedFamilies }) {
                notifyItemChanged(index, PAYLOAD_UNCENSORED_STATE)
            }
        }
    }

    fun updateResidualAdapterFamilyState(familyKey: String, ui: ResidualAdapterFamilyUi) {
        residualAdapterStates[familyKey] = ui
        families.forEachIndexed { index, group ->
            if (group.tiers.any { ResidualAdapterManager.adapterForModelId(it.id)?.key == familyKey }) {
                notifyItemChanged(index, PAYLOAD_UNCENSORED_STATE)
            }
        }
    }

    fun updateSelection(modelId: String) {
        val oldFamilyIdx = familyIndexOf(currentSelectedId)
        currentSelectedId = modelId
        val newFamilyIdx = familyIndexOf(modelId)
        if (newFamilyIdx >= 0) {
            userPinnedTierByFamily[families[newFamilyIdx].familyId] = modelId
        }
        if (oldFamilyIdx >= 0 && oldFamilyIdx != newFamilyIdx) {
            notifyItemChanged(oldFamilyIdx)
        }
        if (newFamilyIdx >= 0) {
            notifyItemChanged(newFamilyIdx)
        }
    }

    fun setStates(newStates: Map<String, ModelRowUi>) {
        states.clear()
        states.putAll(newStates)
        notifyDataSetChanged()
    }

    fun updateModelsAndStates(
        newModels: List<ModelInfo>,
        selectedId: String,
        newStates: Map<String, ModelRowUi>
    ) {
        val selectionChanged = selectedId != currentSelectedId
        rebuildFamilies(newModels)
        pruneStalePins()
        if (selectionChanged && selectedId.isNotEmpty()) {
            val newFamilyIdx = familyIndexOf(selectedId)
            if (newFamilyIdx >= 0) {
                userPinnedTierByFamily.remove(families[newFamilyIdx].familyId)
            }
        }
        currentSelectedId = selectedId
        states.clear()
        states.putAll(newStates)
        progressHolder = null
        notifyDataSetChanged()
    }

    fun stateOf(modelId: String): ModelRowState? = states[modelId]?.state

    fun updateRow(modelId: String, ui: ModelRowUi) {
        states[modelId] = ui
        val familyIdx = familyIndexOf(modelId)
        if (familyIdx >= 0) notifyItemChanged(familyIdx)
    }

    fun setProgressTarget(modelId: String?) {
        val previous = progressModelId
        progressModelId = modelId
        progressHolder = null
        if (modelId != null && modelId != previous) {
            val familyIdx = familyIndexOf(modelId)
            if (familyIdx >= 0) {
                userPinnedTierByFamily[families[familyIdx].familyId] = modelId
                notifyItemChanged(familyIdx)
            }
        }
    }

    /** In-place progress update to avoid rebinding/flicker during download. */
    fun updateProgress(modelId: String, fraction: Float, message: String?) {
        states[modelId] = (states[modelId] ?: ModelRowUi(state = ModelRowState.DOWNLOADING))
            .copy(state = ModelRowState.DOWNLOADING, fraction = fraction, message = message)
        if (modelId == progressModelId) {
            progressHolder?.takeIf { it.boundModelId == modelId }?.let { holder ->
                holder.progress.visibility = View.VISIBLE
                holder.progress.setProgressCompat((fraction * 100f).toInt().coerceIn(0, 100), false)
                holder.tvState.visibility = View.VISIBLE
                holder.tvState.text = message ?: holder.itemView.context.getString(R.string.status_downloading)
            }
        }
    }

    /** In-place progress update while a downloaded model is copied to external storage. */
    fun updateMoveProgress(modelId: String, fraction: Float, message: String?) {
        states[modelId] = (states[modelId] ?: ModelRowUi(state = ModelRowState.MOVING))
            .copy(state = ModelRowState.MOVING, fraction = fraction, message = message)
        if (modelId == progressModelId) {
            progressHolder?.takeIf { it.boundModelId == modelId }?.let { holder ->
                holder.progress.visibility = View.VISIBLE
                holder.progress.setProgressCompat((fraction * 100f).toInt().coerceIn(0, 100), false)
                holder.tvState.visibility = View.VISIBLE
                holder.tvState.text = message ?: holder.itemView.context.getString(R.string.move_external_moving)
            }
        }
    }

    private fun rebuildFamilies(models: List<ModelInfo>) {
        families = ModelFamilyGroup.group(models)
        familyIndexByModelId.clear()
        families.forEachIndexed { index, group ->
            for (tier in group.tiers) {
                familyIndexByModelId[tier.id] = index
            }
        }
    }

    private fun pruneStalePins() {
        val validByFamily = families.associate { group ->
            group.familyId to group.tiers.mapTo(HashSet()) { it.id }
        }
        val iter = userPinnedTierByFamily.entries.iterator()
        while (iter.hasNext()) {
            val (familyId, tierId) = iter.next()
            if (validByFamily[familyId]?.contains(tierId) != true) {
                iter.remove()
            }
        }
    }

    private fun familyIndexOf(modelId: String): Int = familyIndexByModelId[modelId] ?: -1
}
