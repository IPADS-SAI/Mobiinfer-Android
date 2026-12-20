package com.mobiinfer.demo

import android.content.res.ColorStateList
import android.graphics.Typeface
import android.view.LayoutInflater
import android.view.View
import android.view.ViewGroup
import android.widget.ImageView
import android.widget.TextView
import androidx.core.content.ContextCompat
import androidx.core.view.ViewCompat
import androidx.recyclerview.widget.RecyclerView
import com.google.android.material.button.MaterialButton
import com.google.android.material.card.MaterialCardView
import com.google.android.material.chip.Chip
import com.google.android.material.chip.ChipGroup
import com.google.android.material.progressindicator.LinearProgressIndicator

enum class ModelRowState { NOT_DOWNLOADED, DOWNLOADING, PAUSED, READY, UPDATE_AVAILABLE }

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
    private val onToggleUncensored: (ModelInfo, Boolean) -> Unit = { _, _ -> },
) : RecyclerView.Adapter<ModelAdapter.ViewHolder>() {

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
        val btnUncensored: MaterialButton = itemView.findViewById(R.id.btn_model_uncensored)
        val btnDownload: MaterialButton = itemView.findViewById(R.id.btn_model_download)
        val btnPause: MaterialButton = itemView.findViewById(R.id.btn_model_pause)
        val btnResume: MaterialButton = itemView.findViewById(R.id.btn_model_resume)
        val btnDelete: MaterialButton = itemView.findViewById(R.id.btn_model_delete)
        var boundModelId: String? = null
    }

    override fun onCreateViewHolder(parent: ViewGroup, viewType: Int): ViewHolder {
        val view = LayoutInflater.from(parent.context)
            .inflate(R.layout.item_model_card, parent, false) as MaterialCardView
        return ViewHolder(view)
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

        bindTierChips(holder, group, activeTier)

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
            (ui.state == ModelRowState.DOWNLOADING || ui.state == ModelRowState.PAUSED)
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
        } else {
            when (ui.state) {
                ModelRowState.NOT_DOWNLOADED -> {
                    holder.tvState.visibility = View.GONE
                    holder.btnDownload.setText(R.string.model_download_confirm)
                    holder.btnDownload.visibility = View.VISIBLE
                    holder.btnPause.visibility = View.GONE
                    holder.btnResume.visibility = View.GONE
                    holder.btnDelete.visibility = View.GONE
                }
                ModelRowState.DOWNLOADING -> {
                    holder.tvState.visibility = View.VISIBLE
                    holder.tvState.text = ui.message ?: ctx.getString(R.string.status_downloading)
                    holder.btnDownload.visibility = View.GONE
                    holder.btnPause.visibility = View.VISIBLE
                    holder.btnResume.visibility = View.GONE
                    holder.btnDelete.visibility = View.GONE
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
                }
                ModelRowState.READY -> {
                    holder.tvState.visibility = View.VISIBLE
                    holder.tvState.text = ctx.getString(R.string.model_ready_state)
                    holder.btnDownload.visibility = View.GONE
                    holder.btnPause.visibility = View.GONE
                    holder.btnResume.visibility = View.GONE
                    holder.btnDelete.visibility = View.VISIBLE
                }
                ModelRowState.UPDATE_AVAILABLE -> {
                    holder.tvState.visibility = View.VISIBLE
                    holder.tvState.text = ctx.getString(R.string.model_update_available_state)
                    holder.btnDownload.setText(R.string.model_update_confirm)
                    holder.btnDownload.visibility = View.VISIBLE
                    holder.btnPause.visibility = View.GONE
                    holder.btnResume.visibility = View.GONE
                    holder.btnDelete.visibility = View.VISIBLE
                }
            }
        }

        if (!activeTier.retired && ui.state == ModelRowState.DOWNLOADING && ui.message == null) {
            holder.tvState.text = ctx.getString(R.string.status_downloading)
        }

        bindUncensoredPill(holder, group, activeTier, ui)

        holder.itemView.setOnClickListener {
            val clickedPos = holder.bindingAdapterPosition
            if (clickedPos == RecyclerView.NO_POSITION) return@setOnClickListener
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

        if (activeTier.id == progressModelId) {
            progressHolder = holder
        } else if (progressHolder === holder) {
            progressHolder = null
        }
    }

    private fun bindUncensoredPill(
        holder: ViewHolder,
        group: ModelFamilyGroup,
        activeTier: ModelInfo,
        ui: ModelRowUi,
    ) {
        val btn = holder.btnUncensored
        val ctx = holder.itemView.context
        val pillState = ModelCardUncensoredState.resolveVisualState(
            model = activeTier,
            backend = activeBackend,
            rowState = ui.state,
            familyStates = residualAdapterStates,
        )
        if (pillState == UncensoredPillVisualState.HIDDEN) {
            btn.visibility = View.GONE
            btn.setOnClickListener(null)
            return
        }

        btn.visibility = View.VISIBLE
        btn.contentDescription = "${group.title} ${ctx.getString(R.string.model_uncensored_label)}"
        when (pillState) {
            UncensoredPillVisualState.OFF -> {
                btn.isEnabled = true
                btn.alpha = 1f
                btn.setText(R.string.model_uncensored_label)
                btn.icon = null
                btn.backgroundTintList = ColorStateList.valueOf(
                    ContextCompat.getColor(ctx, R.color.settings_uncensored_off_bg)
                )
                btn.strokeColor = ColorStateList.valueOf(
                    ContextCompat.getColor(ctx, R.color.settings_uncensored_off_stroke)
                )
                btn.setTextColor(ContextCompat.getColor(ctx, R.color.settings_uncensored_off_text))
                btn.setTypeface(null, Typeface.NORMAL)
                ViewCompat.setStateDescription(btn, ctx.getString(R.string.model_uncensored_state_off))
                btn.setOnClickListener { onToggleUncensored(activeTier, true) }
            }
            UncensoredPillVisualState.LOADING -> {
                btn.isEnabled = false
                btn.alpha = 0.88f
                btn.setText(R.string.model_uncensored_loading)
                btn.icon = null
                btn.backgroundTintList = ColorStateList.valueOf(
                    ContextCompat.getColor(ctx, R.color.settings_uncensored_loading_bg)
                )
                btn.strokeColor = ColorStateList.valueOf(
                    ContextCompat.getColor(ctx, R.color.settings_uncensored_off_stroke)
                )
                btn.setTextColor(ContextCompat.getColor(ctx, R.color.settings_text_secondary))
                btn.setTypeface(null, Typeface.NORMAL)
                ViewCompat.setStateDescription(btn, ctx.getString(R.string.model_uncensored_loading))
                btn.setOnClickListener(null)
            }
            UncensoredPillVisualState.ON -> {
                btn.isEnabled = true
                btn.alpha = 1f
                btn.setText(R.string.model_uncensored_label)
                btn.setIconResource(R.drawable.ic_check)
                btn.iconTint = ColorStateList.valueOf(ContextCompat.getColor(ctx, R.color.primary))
                btn.backgroundTintList = ColorStateList.valueOf(
                    ContextCompat.getColor(ctx, R.color.settings_uncensored_on_bg)
                )
                btn.strokeColor = ColorStateList.valueOf(
                    ContextCompat.getColor(ctx, R.color.settings_uncensored_on_stroke)
                )
                btn.setTextColor(ContextCompat.getColor(ctx, R.color.settings_uncensored_on_text))
                btn.setTypeface(null, Typeface.BOLD)
                ViewCompat.setStateDescription(btn, ctx.getString(R.string.model_uncensored_state_on))
                btn.setOnClickListener { onToggleUncensored(activeTier, false) }
            }
            UncensoredPillVisualState.HIDDEN -> Unit
        }
    }

    private fun bindTierChips(
        holder: ViewHolder,
        group: ModelFamilyGroup,
        activeTier: ModelInfo,
    ) {
        val chipGroup = holder.chipGroupTiers
        chipGroup.removeAllViews()
        if (!group.isMultiTier) {
            chipGroup.visibility = View.GONE
            return
        }
        chipGroup.visibility = View.VISIBLE

        val ctx = holder.itemView.context
        val density = ctx.resources.displayMetrics.density
        val activeBg = ColorStateList.valueOf(ContextCompat.getColor(ctx, R.color.primary_container))
        val activeText = ContextCompat.getColor(ctx, R.color.on_primary_container)
        val activeStroke = ColorStateList.valueOf(ContextCompat.getColor(ctx, R.color.primary))
        val inactiveBg = ColorStateList.valueOf(ContextCompat.getColor(ctx, R.color.settings_pill_bg))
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
                chipMinHeight = 30f * density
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
                    chipStrokeWidth = 1f * density
                    setTypeface(typeface, Typeface.BOLD)
                } else {
                    chipBackgroundColor = inactiveBg
                    setTextColor(inactiveText)
                    chipStrokeColor = inactiveStroke
                    chipStrokeWidth = 0.75f * density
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

    override fun onViewRecycled(holder: ViewHolder) {
        if (holder === progressHolder) progressHolder = null
        holder.boundModelId = null
    }

    override fun getItemCount(): Int = families.size

    fun setActiveBackend(backend: RuntimeBackend?) {
        if (activeBackend == backend) return
        activeBackend = backend
        notifyDataSetChanged()
    }

    fun setResidualAdapterStates(statesByFamily: Map<String, ResidualAdapterFamilyUi>) {
        if (residualAdapterStates == statesByFamily) return
        residualAdapterStates.clear()
        residualAdapterStates.putAll(statesByFamily)
        notifyDataSetChanged()
    }

    fun updateResidualAdapterFamilyState(familyKey: String, ui: ResidualAdapterFamilyUi) {
        residualAdapterStates[familyKey] = ui
        families.forEachIndexed { index, group ->
            if (group.tiers.any { ResidualAdapterManager.adapterForModelId(it.id)?.key == familyKey }) {
                notifyItemChanged(index)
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
