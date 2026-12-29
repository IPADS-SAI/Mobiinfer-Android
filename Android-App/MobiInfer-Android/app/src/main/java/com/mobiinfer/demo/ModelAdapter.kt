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
import com.mobiinfer.demo.capability.CompatibilityVerdict

enum class ModelRowState { NOT_DOWNLOADED, DOWNLOADING, PAUSED, READY, UPDATE_AVAILABLE }

data class ModelRowUi(
    val state: ModelRowState = ModelRowState.NOT_DOWNLOADED,
    val fraction: Float = 0f,
    val message: String? = null,
    /** True when this model is the one currently loaded in the engine. */
    val running: Boolean = false,
    /** Component-level breakdown when [state] is [ModelRowState.UPDATE_AVAILABLE]. */
    val updateInfo: ModelStorage.BundleUpdateInfo? = null,
    val hasStagedDownload: Boolean = false,
    val canStop: Boolean = true,
)

class ModelAdapter(
    models: List<ModelInfo>,
    selectedModelId: String,
    private val onModelSelected: (ModelInfo) -> Unit,
    private val onDownload: (ModelInfo) -> Unit,
    private val onPauseDownload: (ModelInfo) -> Unit,
    private val onCancelDownload: (ModelInfo) -> Unit,
    private val onResume: (ModelInfo) -> Unit,
    private val onDelete: (ModelInfo) -> Unit,
    private val onToggleUncensored: (ModelInfo, Boolean) -> Unit = { _, _ -> },
    private val compatibilityProvider: (ModelInfo) -> CompatibilityVerdict = { it.currentCompatibility() },
) : RecyclerView.Adapter<ModelAdapter.ViewHolder>() {

    companion object {
        private const val PAYLOAD_UNCENSORED_STATE = "uncensored_state"

        internal fun shouldCommitSelectionOnClick(model: ModelInfo, rowState: ModelRowState): Boolean =
            (!model.retired && !model.isLocal) || rowState == ModelRowState.READY

        internal fun formatCompactDownloadSize(bytes: Long?): String? {
            if (bytes == null || bytes <= 0L) return null
            val mib = bytes.toDouble() / (1024.0 * 1024.0)
            return if (mib >= 1024.0) {
                String.format(java.util.Locale.ROOT, "%.1f GB", mib / 1024.0)
            } else {
                val roundedMb = kotlin.math.round(mib).toLong().coerceAtLeast(1L)
                "$roundedMb MB"
            }
        }

        internal fun formatBundleUpdateSummary(
            ctx: android.content.Context,
            info: ModelStorage.BundleUpdateInfo?,
        ): String {
            if (info == null || !info.hasAnyUpdate) {
                return ctx.getString(R.string.model_update_available_state)
            }
            val parts = ArrayList<String>(3)
            if (info.hasDraftUpdate) parts.add(ctx.getString(R.string.model_update_component_draft))
            if (info.hasMmprojUpdate) parts.add(ctx.getString(R.string.model_update_component_vision))
            if (info.hasExpertsUpdate) parts.add(ctx.getString(R.string.model_update_component_experts))
            if (parts.isEmpty()) {
                return ctx.getString(R.string.model_update_available_state)
            }
            val joined = parts.joinToString(ctx.getString(R.string.model_update_component_separator))
            val sizeText = formatCompactDownloadSize(info.estimatedDownloadBytes)
            return if (sizeText != null) {
                ctx.getString(R.string.model_update_available_components_size, joined, sizeText)
            } else {
                ctx.getString(R.string.model_update_available_components, joined)
            }
        }
    }

    private var families: List<ModelFamilyGroup> = emptyList()
    private val familyIndexByModelId = HashMap<String, Int>()
    private val userPinnedTierByFamily = HashMap<String, String>()
    private var currentSelectedId = selectedModelId
    private val states = mutableMapOf<String, ModelRowUi>()
    private var activeBackend: RuntimeBackend? = null
    private val residualAdapterStates = HashMap<String, ResidualAdapterFamilyUi>()
    private val boundHolders = HashMap<String, ViewHolder>()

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
        val btnPauseDownload: MaterialButton = itemView.findViewById(R.id.btn_model_pause_download)
        val btnCancelDownload: MaterialButton = itemView.findViewById(R.id.btn_model_cancel_download)
        val btnResume: MaterialButton = itemView.findViewById(R.id.btn_model_resume)
        val btnDelete: MaterialButton = itemView.findViewById(R.id.btn_model_delete)
        var boundModelId: String? = null
        var boundChipFamilyId: String? = null
        var boundTierIds: List<String> = emptyList()
        val tierChipViews = ArrayList<Chip>()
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

        holder.boundModelId?.let { boundHolders.remove(it, holder) }
        holder.boundModelId = activeTier.id
        holder.tvName.text = if (activeTier.isLocal) ModelFamilyGroup.localizedDisplayName(ctx, activeTier) else group.title
        val badge = group.backendBadge
        if (badge != null) {
            holder.tvBackendBadge.text = badge
            holder.tvBackendBadge.visibility = View.VISIBLE
        } else {
            holder.tvBackendBadge.visibility = View.GONE
        }
        val description = activeTier.getDescription(ctx)
        val verdict = compatibilityProvider(activeTier)
        val compatUi = CapabilityCardBinder.buildRowCompatibility(verdict)
        val compatLine = compatUi?.let { uiModel ->
            ctx.getString(
                R.string.compat_row_notice_format,
                ctx.getString(uiModel.badgeRes),
                ctx.getString(uiModel.detailRes),
            )
        }
        holder.tvDesc.maxLines = if (compatLine != null) 3 else 2
        holder.tvDesc.text = if (compatLine == null) description else "$compatLine\n$description"

        val pillState = ModelCardUncensoredState.resolveVisualState(
            model = activeTier,
            backend = activeBackend,
            rowState = ui.state,
            familyStates = residualAdapterStates,
        )
        bindTierChips(holder, group, activeTier, pillState)

        val isSelected = activeTier.id == currentSelectedId
        val isReadyActive = !activeTier.retired && ui.state == ModelRowState.READY
        val isUpdateActive = !activeTier.retired && ui.state == ModelRowState.UPDATE_AVAILABLE
        holder.card.isSelected = isSelected
        // Keep downloaded and deprecated cards on the clean neutral card surface
        // (never flood the whole card green or yellow); distinguish downloaded models
        // with a soft lavender border and update-available models with an orchid-amethyst border.
        val bgColorRes = if (isSelected) {
            R.color.settings_card_selected_surface
        } else {
            R.color.settings_card_surface
        }
        val strokeColorRes = when {
            isSelected && isUpdateActive -> R.color.settings_update_chip_active_stroke
            isSelected -> R.color.primary
            isUpdateActive -> R.color.settings_card_update_stroke
            isReadyActive -> R.color.settings_card_ready_stroke
            else -> R.color.settings_card_stroke
        }
        val strokeWidthDp = when {
            isSelected -> 1.5f
            isUpdateActive || isReadyActive -> 1.2f
            else -> 1f
        }
        holder.card.setCardBackgroundColor(ContextCompat.getColor(ctx, bgColorRes))
        holder.card.strokeColor = ContextCompat.getColor(ctx, strokeColorRes)
        holder.card.strokeWidth = (strokeWidthDp * density).toInt().coerceAtLeast(1)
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

        val canDownload = !activeTier.retired && !activeTier.isLocal
        val showProgress = canDownload &&
            (ui.state == ModelRowState.DOWNLOADING || ui.state == ModelRowState.PAUSED)
        holder.progress.visibility = if (showProgress) View.VISIBLE else View.GONE
        if (showProgress) {
            holder.progress.isIndeterminate = false
            holder.progress.setProgressCompat((ui.fraction * 100f).toInt().coerceIn(0, 100), false)
        }

        val canPause = canDownload && ui.state == ModelRowState.DOWNLOADING && ui.canStop
        val canCancel = canPause || (canDownload && ui.state == ModelRowState.PAUSED)
        holder.btnPauseDownload.visibility = if (canPause) View.VISIBLE else View.GONE
        holder.btnCancelDownload.visibility = if (canCancel) View.VISIBLE else View.GONE

        if (activeTier.isLocal && ui.state != ModelRowState.READY) {
            holder.tvState.visibility = View.VISIBLE
            holder.tvState.setText(R.string.local_import_missing)
            applyStateBadgeStyle(holder.tvState, StateBadgeStyle.WARN)
            holder.btnDownload.visibility = View.GONE
            holder.btnResume.visibility = View.GONE
            holder.btnDelete.visibility = View.VISIBLE
        } else if (activeTier.retired) {
            holder.tvState.visibility = View.VISIBLE
            holder.tvState.text = if (ui.state == ModelRowState.READY) {
                ctx.getString(R.string.model_retired_ready_state)
            } else {
                ctx.getString(R.string.model_retired_incomplete_state)
            }
            applyStateBadgeStyle(holder.tvState, StateBadgeStyle.WARN)
            holder.btnDownload.visibility = View.GONE
            holder.btnResume.visibility = View.GONE
            holder.btnDelete.visibility = View.VISIBLE
        } else {
            when (ui.state) {
                ModelRowState.NOT_DOWNLOADED -> {
                    holder.tvState.text = ""
                    holder.tvState.visibility = View.INVISIBLE
                    applyStateBadgeStyle(holder.tvState, StateBadgeStyle.PLAIN)
                    holder.btnDownload.setText(R.string.model_download_confirm)
                    holder.btnDownload.backgroundTintList =
                        ColorStateList.valueOf(ContextCompat.getColor(ctx, R.color.primary))
                    holder.btnDownload.setTextColor(ContextCompat.getColor(ctx, R.color.on_primary))
                    holder.btnDownload.visibility = View.VISIBLE
                    holder.btnResume.visibility = View.GONE
                    holder.btnDelete.visibility = View.GONE
                }
                ModelRowState.DOWNLOADING -> {
                    holder.tvState.visibility = View.VISIBLE
                    holder.tvState.text = ui.message ?: ctx.getString(R.string.status_downloading)
                    applyStateBadgeStyle(holder.tvState, StateBadgeStyle.PLAIN)
                    holder.btnDownload.visibility = View.GONE
                    holder.btnResume.visibility = View.GONE
                    holder.btnDelete.visibility = View.GONE
                }
                ModelRowState.PAUSED -> {
                    holder.tvState.visibility = View.VISIBLE
                    holder.tvState.text = ui.message ?: ctx.getString(
                        R.string.model_paused_progress,
                        (ui.fraction * 100f).toInt().coerceIn(0, 100)
                    )
                    applyStateBadgeStyle(holder.tvState, StateBadgeStyle.PLAIN)
                    holder.btnDownload.visibility = View.GONE
                    holder.btnResume.visibility = View.VISIBLE
                    holder.btnDelete.visibility = if (ui.hasStagedDownload) View.GONE else View.VISIBLE
                }
                ModelRowState.READY -> {
                    holder.tvState.visibility = View.VISIBLE
                    holder.tvState.text = "\u2713 ${ctx.getString(R.string.model_ready_state)}"
                    applyStateBadgeStyle(holder.tvState, StateBadgeStyle.READY)
                    holder.btnDownload.visibility = View.GONE
                    holder.btnResume.visibility = View.GONE
                    holder.btnDelete.visibility = View.VISIBLE
                }
                ModelRowState.UPDATE_AVAILABLE -> {
                    holder.tvState.visibility = View.VISIBLE
                    holder.tvState.text = formatBundleUpdateSummary(ctx, ui.updateInfo)
                    applyStateBadgeStyle(holder.tvState, StateBadgeStyle.UPDATE)
                    holder.btnDownload.setText(R.string.model_update_confirm)
                    holder.btnDownload.backgroundTintList =
                        ColorStateList.valueOf(ContextCompat.getColor(ctx, R.color.settings_update_button_bg))
                    holder.btnDownload.setTextColor(ContextCompat.getColor(ctx, R.color.settings_update_button_text))
                    holder.btnDownload.visibility = View.VISIBLE
                    holder.btnResume.visibility = View.GONE
                    holder.btnDelete.visibility = View.VISIBLE
                }
            }
        }

        if (!activeTier.retired && ui.state == ModelRowState.DOWNLOADING && ui.message == null) {
            holder.tvState.text = ctx.getString(R.string.status_downloading)
        }

        holder.btnDownload.alpha = if (compatUi?.hardBlocked == true) 0.55f else 1f

        holder.itemView.setOnClickListener {
            val clickedPos = holder.bindingAdapterPosition
            if (clickedPos == RecyclerView.NO_POSITION) return@setOnClickListener
            val actionGate = CapabilityCardBinder.evaluateActionGate(compatibilityProvider(activeTier))
            val canSelect = shouldCommitSelectionOnClick(activeTier, ui.state)
            if (canSelect &&
                activeTier.id == currentSelectedId &&
                !LlamaEngine.isTemporaryBackendFallback() &&
                actionGate !is CapabilityCardBinder.ActionGateDecision.HardBlock
            ) {
                return@setOnClickListener
            }
            if (!canSelect || actionGate !is CapabilityCardBinder.ActionGateDecision.Allow) {
                onModelSelected(activeTier)
                return@setOnClickListener
            }
            if (activeTier.id != currentSelectedId) {
                selectTierAtPosition(clickedPos, group, activeTier)
            } else if (LlamaEngine.isTemporaryBackendFallback()) {
                onModelSelected(activeTier)
            }
        }

        holder.btnDownload.setOnClickListener { onDownload(activeTier) }
        holder.btnPauseDownload.setOnClickListener { onPauseDownload(activeTier) }
        holder.btnCancelDownload.setOnClickListener { onCancelDownload(activeTier) }
        holder.btnResume.setOnClickListener { onResume(activeTier) }
        holder.btnDelete.setOnClickListener { onDelete(activeTier) }

        boundHolders[activeTier.id] = holder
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
        if (!ModelCardUncensoredState.shouldShowTierChipGroup(group.isMultiTier, pillState)) {
            clearTierChips(holder)
            chipGroup.visibility = View.GONE
            holder.lastUncensoredFamilyKey = null
            holder.lastUncensoredState = UncensoredPillVisualState.HIDDEN
            return
        }
        chipGroup.visibility = View.VISIBLE

        val ctx = holder.itemView.context
        val density = ctx.resources.displayMetrics.density
        val palette = ChipPalette.fromContext(ctx)
        val wantChips = group.isMultiTier
        val wantPill = pillState != UncensoredPillVisualState.HIDDEN
        val tierIds = if (wantChips) group.tiers.map { it.id } else emptyList()

        // Reuse existing Chip views and the inline Uncensored mini-switch in place
        // whenever the bound family/tier structure is unchanged. Destroying and
        // re-adding Material Chips via removeAllViews() triggers a 1-frame over-wide
        // remeasurement/wrap jitter inside ChipGroup on every selection tap.
        val canReuseChips = if (wantChips) {
            holder.boundChipFamilyId == group.familyId &&
                holder.boundTierIds == tierIds &&
                holder.tierChipViews.size == group.tiers.size &&
                holder.tierChipViews.all { it.parent === chipGroup }
        } else {
            holder.boundChipFamilyId == group.familyId &&
                holder.boundTierIds.isEmpty() &&
                holder.tierChipViews.isEmpty()
        }

        if (canReuseChips) {
            if (wantChips) {
                group.tiers.forEachIndexed { index, tier ->
                    bindTierChip(
                        chip = holder.tierChipViews[index],
                        holder = holder,
                        group = group,
                        tier = tier,
                        activeTier = activeTier,
                        density = density,
                        palette = palette,
                    )
                }
            }
            if (wantPill) {
                val container = holder.activeUncensoredContainer
                val label = holder.activeUncensoredLabel
                val track = holder.activeUncensoredTrack
                val thumb = holder.activeUncensoredThumb
                if (container != null &&
                    label != null &&
                    track != null &&
                    thumb != null &&
                    container.parent === chipGroup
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
                } else {
                    appendUncensoredMiniSwitch(holder, chipGroup, group, activeTier, pillState)
                }
            } else {
                removeUncensoredMiniSwitch(holder)
                holder.lastUncensoredFamilyKey = null
                holder.lastUncensoredState = UncensoredPillVisualState.HIDDEN
            }
            return
        }

        clearTierChips(holder)
        holder.boundChipFamilyId = group.familyId
        holder.boundTierIds = tierIds

        if (wantChips) {
            for (tier in group.tiers) {
                val chip = createTierChip(ctx, density)
                bindTierChip(
                    chip = chip,
                    holder = holder,
                    group = group,
                    tier = tier,
                    activeTier = activeTier,
                    density = density,
                    palette = palette,
                )
                holder.tierChipViews.add(chip)
                chipGroup.addView(chip)
            }
        }

        if (wantPill) {
            appendUncensoredMiniSwitch(holder, chipGroup, group, activeTier, pillState)
        } else {
            holder.lastUncensoredFamilyKey = null
            holder.lastUncensoredState = UncensoredPillVisualState.HIDDEN
        }
    }

    private class ChipPalette(
        val activeBg: ColorStateList,
        val activeText: Int,
        val activeStroke: ColorStateList,
        val inactiveBg: ColorStateList,
        val inactiveText: Int,
        val inactiveStroke: ColorStateList,
        val readyActiveBg: ColorStateList,
        val readyInactiveBg: ColorStateList,
        val readyText: Int,
        val readyActiveStroke: ColorStateList,
        val readyInactiveStroke: ColorStateList,
        val updateActiveBg: ColorStateList,
        val updateInactiveBg: ColorStateList,
        val updateText: Int,
        val updateActiveStroke: ColorStateList,
        val updateInactiveStroke: ColorStateList,
        val warnActiveBg: ColorStateList,
        val warnInactiveBg: ColorStateList,
        val warnText: Int,
        val warnActiveStroke: ColorStateList,
        val warnInactiveStroke: ColorStateList,
    ) {
        companion object {
            fun fromContext(ctx: android.content.Context): ChipPalette = ChipPalette(
                activeBg = ColorStateList.valueOf(ContextCompat.getColor(ctx, R.color.primary_container)),
                activeText = ContextCompat.getColor(ctx, R.color.settings_uncensored_on_text),
                activeStroke = ColorStateList.valueOf(ContextCompat.getColor(ctx, R.color.primary)),
                inactiveBg = ColorStateList.valueOf(ContextCompat.getColor(ctx, R.color.settings_card_surface)),
                inactiveText = ContextCompat.getColor(ctx, R.color.settings_text_secondary),
                inactiveStroke = ColorStateList.valueOf(ContextCompat.getColor(ctx, R.color.settings_chip_stroke)),
                readyActiveBg = ColorStateList.valueOf(ContextCompat.getColor(ctx, R.color.settings_ready_chip_active_bg)),
                readyInactiveBg = ColorStateList.valueOf(ContextCompat.getColor(ctx, R.color.settings_ready_badge_bg)),
                readyText = ContextCompat.getColor(ctx, R.color.settings_ready_badge_text),
                readyActiveStroke = ColorStateList.valueOf(ContextCompat.getColor(ctx, R.color.settings_ready_chip_active_stroke)),
                readyInactiveStroke = ColorStateList.valueOf(ContextCompat.getColor(ctx, R.color.settings_ready_badge_stroke)),
                updateActiveBg = ColorStateList.valueOf(ContextCompat.getColor(ctx, R.color.settings_update_chip_active_bg)),
                updateInactiveBg = ColorStateList.valueOf(ContextCompat.getColor(ctx, R.color.settings_update_badge_bg)),
                updateText = ContextCompat.getColor(ctx, R.color.settings_update_badge_text),
                updateActiveStroke = ColorStateList.valueOf(ContextCompat.getColor(ctx, R.color.settings_update_chip_active_stroke)),
                updateInactiveStroke = ColorStateList.valueOf(ContextCompat.getColor(ctx, R.color.settings_update_badge_stroke)),
                warnActiveBg = ColorStateList.valueOf(ContextCompat.getColor(ctx, R.color.settings_retired_chip_active_bg)),
                warnInactiveBg = ColorStateList.valueOf(ContextCompat.getColor(ctx, R.color.settings_retired_badge_bg)),
                warnText = ContextCompat.getColor(ctx, R.color.settings_retired_badge_text),
                warnActiveStroke = ColorStateList.valueOf(ContextCompat.getColor(ctx, R.color.settings_retired_chip_active_stroke)),
                warnInactiveStroke = ColorStateList.valueOf(ContextCompat.getColor(ctx, R.color.settings_retired_badge_stroke)),
            )
        }
    }

    private fun createTierChip(ctx: android.content.Context, density: Float): Chip =
        Chip(ctx).apply {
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
            textSize = 11.5f
        }

    private fun bindTierChip(
        chip: Chip,
        holder: ViewHolder,
        group: ModelFamilyGroup,
        tier: ModelInfo,
        activeTier: ModelInfo,
        density: Float,
        palette: ChipPalette,
    ) {
        val ctx = holder.itemView.context
        val tierState = states[tier.id]?.state ?: ModelRowState.NOT_DOWNLOADED
        val baseLabel = ModelFamilyGroup.resolveTierLabel(ctx, tier)
        val formattedLabel = ModelFamilyGroup.formatChipLabel(baseLabel, tierState)
        val isActive = tier.id == activeTier.id
        val isSelectedTier = tier.id == currentSelectedId
        val isRetiredTier = tier.retired
        val isUpdateTier = !tier.retired && tierState == ModelRowState.UPDATE_AVAILABLE
        val isReadyTier = !tier.retired && tierState == ModelRowState.READY

        if (chip.text?.toString() != formattedLabel) {
            chip.text = formattedLabel
        }
        when {
            isRetiredTier && isSelectedTier -> {
                chip.chipBackgroundColor = palette.warnActiveBg
                chip.setTextColor(palette.warnText)
                chip.chipStrokeColor = palette.warnActiveStroke
                chip.chipStrokeWidth = kotlin.math.round(1.4f * density).coerceAtLeast(1f)
                chip.setTypeface(null, Typeface.BOLD)
            }
            isRetiredTier -> {
                chip.chipBackgroundColor = palette.warnInactiveBg
                chip.setTextColor(palette.warnText)
                chip.chipStrokeColor = palette.warnInactiveStroke
                chip.chipStrokeWidth = kotlin.math.round(1f * density).coerceAtLeast(1f)
                chip.setTypeface(null, if (isActive) Typeface.BOLD else Typeface.NORMAL)
            }
            isUpdateTier && isSelectedTier -> {
                chip.chipBackgroundColor = palette.updateActiveBg
                chip.setTextColor(palette.updateText)
                chip.chipStrokeColor = palette.updateActiveStroke
                chip.chipStrokeWidth = kotlin.math.round(1.5f * density).coerceAtLeast(1f)
                chip.setTypeface(null, Typeface.BOLD)
            }
            isUpdateTier -> {
                chip.chipBackgroundColor = palette.updateInactiveBg
                chip.setTextColor(palette.updateText)
                chip.chipStrokeColor = palette.updateInactiveStroke
                chip.chipStrokeWidth = kotlin.math.round(1.1f * density).coerceAtLeast(1f)
                chip.setTypeface(null, if (isActive) Typeface.BOLD else Typeface.NORMAL)
            }
            isReadyTier && isSelectedTier -> {
                chip.chipBackgroundColor = palette.readyActiveBg
                chip.setTextColor(palette.readyText)
                chip.chipStrokeColor = palette.readyActiveStroke
                chip.chipStrokeWidth = kotlin.math.round(1.4f * density).coerceAtLeast(1f)
                chip.setTypeface(null, Typeface.BOLD)
            }
            isReadyTier -> {
                chip.chipBackgroundColor = palette.readyInactiveBg
                chip.setTextColor(palette.readyText)
                chip.chipStrokeColor = palette.readyInactiveStroke
                chip.chipStrokeWidth = kotlin.math.round(1f * density).coerceAtLeast(1f)
                chip.setTypeface(null, if (isActive) Typeface.BOLD else Typeface.NORMAL)
            }
            isSelectedTier -> {
                chip.chipBackgroundColor = palette.activeBg
                chip.setTextColor(palette.activeText)
                chip.chipStrokeColor = palette.activeStroke
                chip.chipStrokeWidth = kotlin.math.round(1.2f * density).coerceAtLeast(1f)
                chip.setTypeface(null, Typeface.BOLD)
            }
            isActive -> {
                chip.chipBackgroundColor = palette.activeBg
                chip.setTextColor(palette.activeText)
                chip.chipStrokeColor = palette.inactiveStroke
                chip.chipStrokeWidth = kotlin.math.round(1f * density).coerceAtLeast(1f)
                chip.setTypeface(null, Typeface.BOLD)
            }
            else -> {
                chip.chipBackgroundColor = palette.inactiveBg
                chip.setTextColor(palette.inactiveText)
                chip.chipStrokeColor = palette.inactiveStroke
                chip.chipStrokeWidth = kotlin.math.round(1f * density).coerceAtLeast(1f)
                chip.setTypeface(null, Typeface.NORMAL)
            }
        }
        chip.setOnClickListener {
            val clickedPos = holder.bindingAdapterPosition
            if (clickedPos == RecyclerView.NO_POSITION) return@setOnClickListener
            // Chips browse a family tier. The card itself selects a model for chat.
            userPinnedTierByFamily[group.familyId] = tier.id
            if (tier.id != activeTier.id) notifyItemChanged(clickedPos)
        }
    }

    private fun selectTierAtPosition(clickedPos: Int, group: ModelFamilyGroup, tier: ModelInfo) {
        val oldFamilyIdx = familyIndexOf(currentSelectedId)
        currentSelectedId = tier.id
        userPinnedTierByFamily[group.familyId] = tier.id
        if (oldFamilyIdx >= 0 && oldFamilyIdx != clickedPos) {
            notifyItemChanged(oldFamilyIdx)
        }
        notifyItemChanged(clickedPos)
        onModelSelected(tier)
    }

    private fun removeUncensoredMiniSwitch(holder: ViewHolder) {
        holder.activeUncensoredThumb?.animate()?.cancel()
        holder.activeUncensoredContainer?.let { container ->
            if (container.parent === holder.chipGroupTiers) {
                holder.chipGroupTiers.removeView(container)
            }
        }
        holder.activeUncensoredContainer = null
        holder.activeUncensoredLabel = null
        holder.activeUncensoredTrack = null
        holder.activeUncensoredThumb = null
    }

    private fun clearTierChips(holder: ViewHolder) {
        holder.activeUncensoredThumb?.animate()?.cancel()
        holder.activeUncensoredContainer = null
        holder.activeUncensoredLabel = null
        holder.activeUncensoredTrack = null
        holder.activeUncensoredThumb = null
        holder.tierChipViews.clear()
        holder.boundChipFamilyId = null
        holder.boundTierIds = emptyList()
        holder.chipGroupTiers.removeAllViews()
    }

    override fun onViewRecycled(holder: ViewHolder) {
        holder.boundModelId?.let { boundHolders.remove(it, holder) }
        clearTierChips(holder)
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

    fun refreshCompatibility() {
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
        boundHolders.clear()
        notifyDataSetChanged()
    }

    fun stateOf(modelId: String): ModelRowState? = states[modelId]?.state

    fun updateRow(modelId: String, ui: ModelRowUi) {
        states[modelId] = ui
        val familyIdx = familyIndexOf(modelId)
        if (familyIdx >= 0) notifyItemChanged(familyIdx)
    }

    /** Update each downloading tier without rebinding unaffected cards. */
    fun updateProgress(modelId: String, fraction: Float, message: String?, canStop: Boolean) {
        val previous = states[modelId]
        val ui = (previous ?: ModelRowUi()).copy(
            state = ModelRowState.DOWNLOADING, fraction = fraction, message = message, canStop = canStop
        )
        if (previous == ui) return
        states[modelId] = ui
        if (previous?.state != ModelRowState.DOWNLOADING) {
            val index = familyIndexOf(modelId)
            if (index >= 0) notifyItemChanged(index)
            return
        }
        boundHolders[modelId]?.takeIf { it.boundModelId == modelId }?.let { holder ->
            holder.progress.setProgressCompat((fraction * 100f).toInt().coerceIn(0, 100), false)
            holder.tvState.text = message ?: holder.itemView.context.getString(R.string.status_downloading)
            val actionsVisibility = if (canStop) View.VISIBLE else View.GONE
            holder.btnPauseDownload.visibility = actionsVisibility
            holder.btnCancelDownload.visibility = actionsVisibility
        }
    }

    private enum class StateBadgeStyle { PLAIN, READY, UPDATE, WARN }

    private fun applyStateBadgeStyle(tv: TextView, style: StateBadgeStyle) {
        val ctx = tv.context
        val density = ctx.resources.displayMetrics.density
        when (style) {
            StateBadgeStyle.PLAIN -> {
                tv.background = null
                tv.setPadding(0, 0, 0, 0)
                tv.setTextColor(ContextCompat.getColor(ctx, R.color.settings_text_secondary))
                tv.setTypeface(null, Typeface.NORMAL)
            }
            StateBadgeStyle.READY -> {
                val padH = kotlin.math.round(9f * density).toInt()
                val padV = kotlin.math.round(3.5f * density).toInt()
                tv.setBackgroundResource(R.drawable.bg_ready_badge)
                tv.setPadding(padH, padV, padH, padV)
                tv.setTextColor(ContextCompat.getColor(ctx, R.color.settings_ready_badge_text))
                tv.setTypeface(null, Typeface.BOLD)
            }
            StateBadgeStyle.UPDATE -> {
                val padH = kotlin.math.round(9f * density).toInt()
                val padV = kotlin.math.round(3.5f * density).toInt()
                tv.setBackgroundResource(R.drawable.bg_update_badge)
                tv.setPadding(padH, padV, padH, padV)
                tv.setTextColor(ContextCompat.getColor(ctx, R.color.settings_update_badge_text))
                tv.setTypeface(null, Typeface.BOLD)
            }
            StateBadgeStyle.WARN -> {
                val padH = kotlin.math.round(9f * density).toInt()
                val padV = kotlin.math.round(3.5f * density).toInt()
                tv.setBackgroundResource(R.drawable.bg_warn_badge)
                tv.setPadding(padH, padV, padH, padV)
                tv.setTextColor(ContextCompat.getColor(ctx, R.color.settings_retired_badge_text))
                tv.setTypeface(null, Typeface.BOLD)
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
