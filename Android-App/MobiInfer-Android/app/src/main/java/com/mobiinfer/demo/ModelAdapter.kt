package com.mobiinfer.demo

import android.animation.ValueAnimator
import android.content.res.ColorStateList
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.graphics.drawable.InsetDrawable
import android.text.TextUtils
import android.util.TypedValue
import android.view.Gravity
import android.view.animation.AccelerateInterpolator
import android.view.animation.DecelerateInterpolator
import android.view.LayoutInflater
import android.view.View
import android.view.ViewGroup
import android.widget.FrameLayout
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.TextView
import android.widget.Toast
import androidx.core.content.ContextCompat
import androidx.core.view.AccessibilityDelegateCompat
import androidx.core.view.ViewCompat
import androidx.core.view.accessibility.AccessibilityNodeInfoCompat
import androidx.recyclerview.widget.RecyclerView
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

        internal fun canRemoteDownload(model: ModelInfo): Boolean =
            !model.retired && !model.isLocal && (model.hasRemoteSources || model.hasDirectUrls)

        internal fun shouldCommitSelectionOnClick(model: ModelInfo, rowState: ModelRowState): Boolean =
            canRemoteDownload(model) || rowState == ModelRowState.READY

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
    private val progressShownByModel = HashMap<String, Boolean>()

    init {
        rebuildFamilies(models)
    }

    class ViewHolder(val card: ModelCardView) : RecyclerView.ViewHolder(card) {
        val tvName: TextView = itemView.findViewById(R.id.tv_model_name)
        val tvBackendBadge: TextView = itemView.findViewById(R.id.tv_backend_badge)
        val tvDesc: TextView = itemView.findViewById(R.id.tv_model_desc)
        val chipGroupTiers: ChipGridLayout = itemView.findViewById(R.id.chip_group_tiers)
        val tvState: TextView = itemView.findViewById(R.id.tv_model_state)
        val ivSelected: ImageView = itemView.findViewById(R.id.iv_selected)
        val tvRunning: TextView = itemView.findViewById(R.id.tv_running)
        val tvSize: TextView = itemView.findViewById(R.id.tv_model_size)
        val progressContainer: FrameLayout = itemView.findViewById(R.id.progress_model_container)
        val progress: LinearProgressIndicator = itemView.findViewById(R.id.progress_model)
        var progressAnimator: ValueAnimator? = null
        var descAnimator: ValueAnimator? = null
        val btnDownload: ModelActionButton = itemView.findViewById(R.id.btn_model_download)
        val btnPauseDownload: ModelActionButton = itemView.findViewById(R.id.btn_model_pause_download)
        val btnCancelDownload: ModelActionButton = itemView.findViewById(R.id.btn_model_cancel_download)
        val btnResume: ModelActionButton = itemView.findViewById(R.id.btn_model_resume)
        val btnDelete: ModelActionButton = itemView.findViewById(R.id.btn_model_delete)
        val footer: View = itemView.findViewById(R.id.container_model_footer)
        val rowStatus: LinearLayout = itemView.findViewById(R.id.row_model_status)
        val rowBottomActions: ActionFlowLayout = itemView.findViewById(R.id.row_model_bottom_actions)
        val uncSlot: View = itemView.findViewById(R.id.container_model_uncensored_slot)
        val uncRow: View = itemView.findViewById(R.id.layout_model_uncensored_holder)
        val uncLabel: TextView = itemView.findViewById(R.id.tv_model_uncensored_label)
        val uncTrack: View = itemView.findViewById(R.id.mini_switch_uncensored_track)
        val uncThumb: View = itemView.findViewById(R.id.mini_switch_uncensored_thumb)
        val slotPause: View = itemView.findViewById(R.id.slot_model_pause)
        val slotResume: View = itemView.findViewById(R.id.slot_model_resume)
        val slotCancel: View = itemView.findViewById(R.id.slot_model_cancel)
        val slotDelete: View = itemView.findViewById(R.id.slot_model_delete)
        val slotDownload: FrameLayout = itemView.findViewById(R.id.slot_model_download)
        var boundModelId: String? = null
        var boundChipFamilyId: String? = null
        var boundTierIds: List<String> = emptyList()
        val tierChipViews = ArrayList<TextView>()
        var lastUncensoredFamilyKey: String? = null
        var lastUncensoredState: UncensoredPillVisualState? = null
    }

    override fun onCreateViewHolder(parent: ViewGroup, viewType: Int): ViewHolder {
        val view = LayoutInflater.from(parent.context)
            .inflate(R.layout.item_model_card, parent, false) as ModelCardView
        return ViewHolder(view)
    }

    override fun onAttachedToRecyclerView(recyclerView: RecyclerView) {
        super.onAttachedToRecyclerView(recyclerView)
        recyclerView.clipChildren = false
        recyclerView.clipToPadding = false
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
        val verdict = compatibilityProvider(activeTier)
        val loadedBackend = if (ui.running && LlamaEngine.hasLoadedWeights(activeTier)) LlamaEngine.getLoadedBackend() else null
        val displayTier = activeTier.forBackendDisplay(verdict, loadedBackend)

        holder.boundModelId?.let { boundHolders.remove(it, holder) }
        holder.boundModelId = activeTier.id
        holder.tvName.text = when {
            activeTier.isLocal -> ModelFamilyGroup.localizedDisplayName(ctx, activeTier)
            group.isMultiTier -> group.title
            else -> displayTier.displayName
        }
        holder.tvName.isSelected = true
        val badge = when {
            activeTier.isImage && activeBackend?.isHexagonNpu == true -> "NPU"
            group.isMultiTier -> displayTier.backendBadge
            else -> null
        }
        if (badge != null) {
            holder.tvBackendBadge.text = badge
            holder.tvBackendBadge.visibility = View.VISIBLE
        } else {
            holder.tvBackendBadge.visibility = View.GONE
        }
        val description = activeTier.getDescription(ctx)
        val compatUi = CapabilityCardBinder.buildRowCompatibility(verdict)
        val compatLine = compatUi?.let { uiModel ->
            ctx.getString(
                R.string.compat_row_notice_format,
                ctx.getString(uiModel.badgeRes),
                ctx.getString(uiModel.detailRes),
            )
        }
        val descText = if (compatLine == null) description else "${compatLine}\n${description}"
        applyDescription(holder, group.familyId, descText)

        val pillState = ModelCardUncensoredState.resolveVisualState(
            model = activeTier,
            backend = activeBackend?.let { activeTier.backend },
            rowState = ui.state,
            familyStates = residualAdapterStates,
        )
        bindTierChips(holder, group, activeTier)
        bindUncensoredRow(holder, group, activeTier, pillState)

        val isSelected = activeTier.id == currentSelectedId
        holder.card.isSelected = isSelected
        holder.card.setCardBackgroundColor(ContextCompat.getColor(ctx, R.color.model_card_surface))
        holder.ivSelected.setImageResource(
            if (isSelected) R.drawable.ic_model_radio_on else R.drawable.ic_model_radio_off
        )

        holder.tvState.visibility = View.INVISIBLE
        holder.tvState.text = ""
        applyStateBadgeStyle(holder.tvState, StateBadgeStyle.PLAIN)
        holder.tvRunning.visibility = if (ui.running) View.VISIBLE else View.GONE
        val sizeLabel = ModelInfo.formatApproxStorageSize(activeTier.installedBytes)
        holder.tvSize.text = sizeLabel ?: ""
        holder.tvSize.visibility = if (sizeLabel != null) View.VISIBLE else View.INVISIBLE
        holder.btnDownload.visibility = View.GONE
        holder.btnResume.visibility = View.GONE
        holder.btnDelete.visibility = View.GONE

        val canDownload = canRemoteDownload(activeTier)
        val showProgress = canDownload &&
            (ui.state == ModelRowState.DOWNLOADING || ui.state == ModelRowState.PAUSED)
        if (showProgress) {
            holder.progress.isIndeterminate = false
            holder.progress.setProgressCompat((ui.fraction * 100f).toInt().coerceIn(0, 100), false)
        }
        val previousProgressShown = progressShownByModel[activeTier.id]
        progressShownByModel[activeTier.id] = showProgress
        animateProgressContainer(holder, showProgress, previousProgressShown, ctx)

        val canPause = canDownload && ui.state == ModelRowState.DOWNLOADING && ui.canStop
        val canCancel = canPause || (canDownload && ui.state == ModelRowState.PAUSED)
        holder.btnPauseDownload.visibility = if (canPause) View.VISIBLE else View.GONE
        holder.btnCancelDownload.visibility = if (canCancel) View.VISIBLE else View.GONE

        if (activeTier.isLocal && ui.state != ModelRowState.READY) {
            holder.tvState.visibility = View.VISIBLE
            holder.tvState.setText(R.string.local_import_missing)
            applyStateBadgeStyle(holder.tvState, StateBadgeStyle.WARN)
            holder.btnDelete.visibility = View.VISIBLE
        } else if (activeTier.retired) {
            holder.tvState.visibility = View.VISIBLE
            holder.tvState.text = if (ui.state == ModelRowState.READY) {
                ctx.getString(R.string.model_retired_ready_state)
            } else {
                ctx.getString(R.string.model_retired_incomplete_state)
            }
            applyStateBadgeStyle(holder.tvState, StateBadgeStyle.WARN)
            holder.btnDelete.visibility = View.VISIBLE
        } else if (!canDownload && ui.state != ModelRowState.READY) {
            holder.tvState.visibility = View.VISIBLE
            holder.tvState.setText(R.string.local_import_missing)
            applyStateBadgeStyle(holder.tvState, StateBadgeStyle.WARN)
            holder.btnDownload.visibility = View.GONE
            holder.btnResume.visibility = View.GONE
            holder.btnDelete.visibility =
                if (ui.state == ModelRowState.PAUSED && !ui.hasStagedDownload) View.VISIBLE else View.GONE
        } else {
            when (ui.state) {
                ModelRowState.NOT_DOWNLOADED -> {
                    holder.tvState.text = ""
                    holder.tvState.visibility = View.INVISIBLE
                    applyStateBadgeStyle(holder.tvState, StateBadgeStyle.PLAIN)
                    holder.btnDownload.setText(R.string.model_download_confirm)
                    holder.btnDownload.visibility = View.VISIBLE
                }
                ModelRowState.DOWNLOADING -> {
                    holder.tvState.visibility = View.VISIBLE
                    holder.tvState.text = ui.message ?: ctx.getString(R.string.status_downloading)
                    applyStateBadgeStyle(holder.tvState, StateBadgeStyle.PLAIN)
                }
                ModelRowState.PAUSED -> {
                    holder.tvState.visibility = View.VISIBLE
                    holder.tvState.text = ui.message ?: ctx.getString(
                        R.string.model_paused_progress,
                        (ui.fraction * 100f).toInt().coerceIn(0, 100)
                    )
                    applyStateBadgeStyle(holder.tvState, StateBadgeStyle.PLAIN)
                    holder.btnResume.visibility = View.VISIBLE
                    holder.btnDelete.visibility = if (ui.hasStagedDownload) View.GONE else View.VISIBLE
                }
                ModelRowState.READY -> {
                    if (ui.running) {
                        holder.tvState.visibility = View.INVISIBLE
                        holder.tvRunning.visibility = View.VISIBLE
                    } else {
                        holder.tvState.visibility = View.VISIBLE
                        holder.tvState.text = "\u2713 ${ctx.getString(R.string.model_ready_state)}"
                        applyStateBadgeStyle(holder.tvState, StateBadgeStyle.PLAIN)
                    }
                    holder.btnDelete.visibility = View.VISIBLE
                }
                ModelRowState.UPDATE_AVAILABLE -> {
                    holder.tvState.visibility = View.VISIBLE
                    holder.tvState.text = formatBundleUpdateSummary(ctx, ui.updateInfo)
                    applyStateBadgeStyle(holder.tvState, StateBadgeStyle.PLAIN)
                    holder.btnDownload.setText(R.string.model_update_confirm)
                    holder.btnDownload.visibility = View.VISIBLE
                    holder.btnDelete.visibility = View.VISIBLE
                }
            }
        }
        if (!activeTier.retired && ui.state == ModelRowState.DOWNLOADING && ui.message == null) {
            holder.tvState.text = ctx.getString(R.string.status_downloading)
        }

        holder.btnDownload.alpha = if (compatUi?.hardBlocked == true) 0.55f else 1f

        syncActionSlots(holder)
        val footerLp = holder.footer.layoutParams as? LinearLayout.LayoutParams
        if (footerLp != null) {
            footerLp.topMargin = dp(ctx, 8f)
            holder.footer.layoutParams = footerLp
        }

        holder.itemView.setOnClickListener {
            val clickedPos = holder.bindingAdapterPosition
            if (clickedPos == RecyclerView.NO_POSITION) return@setOnClickListener
            if (activeTier.isOmni) {
                onModelSelected(activeTier)
                return@setOnClickListener
            }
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

    private fun animateProgressContainer(
        holder: ViewHolder,
        show: Boolean,
        previousShown: Boolean?,
        ctx: android.content.Context,
    ) {
        val container = holder.progressContainer
        if (holder.progressAnimator?.isRunning == true) {
            if (show && previousShown == true) return
            if (!show && previousShown == false) return
        }
        holder.progressAnimator?.cancel()
        holder.progressAnimator = null
        val targetHeight = dp(ctx, 13f)
        fun setHeight(height: Int) {
            val lp = container.layoutParams
            if (lp.height != height) {
                lp.height = height
                container.layoutParams = lp
            }
        }
        fun showImmediately() {
            setHeight(targetHeight)
            container.visibility = View.VISIBLE
            container.alpha = 1f
        }
        fun hideImmediately() {
            setHeight(0)
            container.visibility = View.GONE
            container.alpha = 1f
        }
        if (show) {
            if (previousShown != false) {
                showImmediately()
                return
            }
            setHeight(0)
            container.visibility = View.VISIBLE
            container.alpha = 0f
            val animator = ValueAnimator.ofInt(0, targetHeight)
            animator.duration = 200L
            animator.interpolator = DecelerateInterpolator()
            animator.addUpdateListener { value ->
                val height = value.animatedValue as Int
                setHeight(height)
                container.alpha = height.toFloat() / targetHeight.toFloat()
            }
            animator.addListener(object : android.animation.AnimatorListenerAdapter() {
                override fun onAnimationEnd(animation: android.animation.Animator) {
                    if (holder.progressAnimator === animation) {
                        holder.progressAnimator = null
                        showImmediately()
                    }
                }
            })
            holder.progressAnimator = animator
            animator.start()
        } else {
            if (previousShown != true) {
                hideImmediately()
                return
            }
            setHeight(targetHeight)
            container.visibility = View.VISIBLE
            container.alpha = 1f
            val animator = ValueAnimator.ofInt(targetHeight, 0)
            animator.duration = 160L
            animator.interpolator = AccelerateInterpolator()
            animator.addUpdateListener { value ->
                val height = value.animatedValue as Int
                setHeight(height)
                container.alpha = height.toFloat() / targetHeight.toFloat()
            }
            animator.addListener(object : android.animation.AnimatorListenerAdapter() {
                override fun onAnimationEnd(animation: android.animation.Animator) {
                    if (holder.progressAnimator === animation) {
                        holder.progressAnimator = null
                        hideImmediately()
                    }
                }
            })
            holder.progressAnimator = animator
            animator.start()
        }
    }

    private fun dp(ctx: android.content.Context, value: Float): Int =
        kotlin.math.round(value * ctx.resources.displayMetrics.density).toInt()

    private fun syncActionSlots(holder: ViewHolder) {
        holder.slotPause.visibility = holder.btnPauseDownload.visibility
        holder.slotResume.visibility = holder.btnResume.visibility
        holder.slotCancel.visibility = holder.btnCancelDownload.visibility
        holder.slotDelete.visibility = holder.btnDelete.visibility
        holder.slotDownload.visibility = holder.btnDownload.visibility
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

    private fun bindUncensoredRow(
        holder: ViewHolder,
        group: ModelFamilyGroup,
        activeTier: ModelInfo,
        pillState: UncensoredPillVisualState,
    ) {
        val container = holder.uncRow
        if (pillState == UncensoredPillVisualState.HIDDEN) {
            container.visibility = View.GONE
            holder.uncSlot.visibility = View.GONE
            holder.lastUncensoredFamilyKey = null
            holder.lastUncensoredState = null
            return
        }
        container.visibility = View.VISIBLE
        holder.uncSlot.visibility = View.VISIBLE
        val ctx = holder.itemView.context
        val density = ctx.resources.displayMetrics.density
        val label = holder.uncLabel
        val track = holder.uncTrack
        val thumb = holder.uncThumb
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
                thumb.animate().translationX(targetX).setDuration(140L).start()
            } else {
                thumb.translationX = targetX
            }
        }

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
                label.setTextColor(ContextCompat.getColor(ctx, R.color.model_card_text_secondary))
                ViewCompat.setBackgroundTintList(
                    track,
                    ColorStateList.valueOf(ContextCompat.getColor(ctx, R.color.model_card_border))
                )
                moveThumb(UncensoredPillVisualState.DISABLED_NOT_DOWNLOADED)
                ViewCompat.setStateDescription(
                    container,
                    ctx.getString(R.string.model_uncensored_download_first_toast)
                )
                container.setOnClickListener {
                    Toast.makeText(ctx, R.string.model_uncensored_download_first_toast, Toast.LENGTH_SHORT).show()
                }
            }
            UncensoredPillVisualState.OFF -> {
                container.isEnabled = true
                container.alpha = 1f
                label.setTextColor(ContextCompat.getColor(ctx, R.color.model_card_text_secondary))
                ViewCompat.setBackgroundTintList(
                    track,
                    ColorStateList.valueOf(ContextCompat.getColor(ctx, R.color.model_card_border))
                )
                moveThumb(UncensoredPillVisualState.OFF)
                ViewCompat.setStateDescription(container, ctx.getString(R.string.model_uncensored_state_off))
                container.setOnClickListener { onToggleUncensored(activeTier, true) }
            }
            UncensoredPillVisualState.LOADING -> {
                container.isEnabled = false
                container.alpha = 0.65f
                label.setTextColor(ContextCompat.getColor(ctx, R.color.model_card_text_secondary))
                ViewCompat.setBackgroundTintList(
                    track,
                    ColorStateList.valueOf(ContextCompat.getColor(ctx, R.color.model_card_brand))
                )
                moveThumb(UncensoredPillVisualState.LOADING)
                ViewCompat.setStateDescription(container, ctx.getString(R.string.model_uncensored_loading))
                container.setOnClickListener {}
            }
            UncensoredPillVisualState.ON -> {
                container.isEnabled = true
                container.alpha = 1f
                label.setTextColor(ContextCompat.getColor(ctx, R.color.model_card_on_brand_soft))
                ViewCompat.setBackgroundTintList(
                    track,
                    ColorStateList.valueOf(ContextCompat.getColor(ctx, R.color.model_card_brand))
                )
                moveThumb(UncensoredPillVisualState.ON)
                ViewCompat.setStateDescription(container, ctx.getString(R.string.model_uncensored_state_on))
                container.setOnClickListener { onToggleUncensored(activeTier, false) }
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
        if (!group.isMultiTier) {
            clearTierChips(holder)
            chipGroup.visibility = View.GONE
            return
        }
        chipGroup.visibility = View.VISIBLE

        val ctx = holder.itemView.context
        val density = ctx.resources.displayMetrics.density
        val touchHeightPx = ctx.resources.getDimensionPixelSize(R.dimen.mobi_touch_target)
        val palette = ChipPalette.fromContext(ctx)
        val tierIds = group.tiers.map { it.id }
        val canReuseChips = holder.boundChipFamilyId == group.familyId &&
            holder.boundTierIds == tierIds &&
            holder.tierChipViews.size == group.tiers.size &&
            holder.tierChipViews.all { it.parent?.parent === chipGroup }
        if (!canReuseChips) {
            clearTierChips(holder)
            holder.boundChipFamilyId = group.familyId
            holder.boundTierIds = tierIds
            for (tier in group.tiers) {
                val slot = FrameLayout(ctx).apply {
                    clipChildren = false
                    clipToPadding = false
                    isClickable = false
                    isFocusable = false
                    importantForAccessibility = View.IMPORTANT_FOR_ACCESSIBILITY_NO
                }
                val chip = createTierChip(ctx, density, touchHeightPx)
                slot.addView(
                    chip,
                    FrameLayout.LayoutParams(
                        ViewGroup.LayoutParams.MATCH_PARENT,
                        touchHeightPx,
                        Gravity.CENTER_VERTICAL
                    )
                )
                chipGroup.addView(slot, ChipGridLayout.LayoutParams())
                holder.tierChipViews.add(chip)
            }
        }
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
                activeBg = ColorStateList.valueOf(ContextCompat.getColor(ctx, R.color.model_card_brand_soft)),
                activeText = ContextCompat.getColor(ctx, R.color.model_card_on_brand_soft),
                activeStroke = ColorStateList.valueOf(ContextCompat.getColor(ctx, R.color.model_card_brand)),
                inactiveBg = ColorStateList.valueOf(ContextCompat.getColor(ctx, R.color.model_card_surface)),
                inactiveText = ContextCompat.getColor(ctx, R.color.model_card_text_secondary),
                inactiveStroke = ColorStateList.valueOf(ContextCompat.getColor(ctx, R.color.model_card_border)),
                readyActiveBg = ColorStateList.valueOf(ContextCompat.getColor(ctx, R.color.model_card_brand_soft)),
                readyInactiveBg = ColorStateList.valueOf(ContextCompat.getColor(ctx, R.color.model_card_brand_soft)),
                readyText = ContextCompat.getColor(ctx, R.color.model_card_on_brand_soft),
                readyActiveStroke = ColorStateList.valueOf(ContextCompat.getColor(ctx, R.color.model_card_brand)),
                readyInactiveStroke = ColorStateList.valueOf(ContextCompat.getColor(ctx, R.color.model_card_brand_border)),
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

    private fun createTierChip(
        ctx: android.content.Context,
        density: Float,
        touchHeightPx: Int,
    ): TextView = TextView(ctx).apply {
        gravity = Gravity.CENTER
        includeFontPadding = false
        isSingleLine = true
        maxLines = 1
        ellipsize = TextUtils.TruncateAt.END
        textSize = 12f
        letterSpacing = 0f
        typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
        setPadding(dp(ctx, 8f), 0, dp(ctx, 8f), 0)
        isClickable = true
        isFocusable = true
        clipToOutline = true
        val inset = ((touchHeightPx - dp(ctx, 32f)) / 2f).toInt().coerceAtLeast(0)
        background = InsetDrawable(
            GradientDrawable().apply {
                shape = GradientDrawable.RECTANGLE
                cornerRadius = 16f * density
            },
            0,
            inset,
            0,
            inset
        )
        val outValue = TypedValue()
        if (ctx.theme.resolveAttribute(android.R.attr.selectableItemBackground, outValue, true)) {
            val ripple = ContextCompat.getDrawable(ctx, outValue.resourceId)
            if (ripple != null) foreground = InsetDrawable(ripple, 0, inset, 0, inset)
        }
    }

    private fun applyTierChipStyle(
        chip: TextView,
        fill: ColorStateList,
        textColor: Int,
        stroke: ColorStateList,
        strokeWidthPx: Int,
    ) {
        val bg = (chip.background as? InsetDrawable)?.drawable as? GradientDrawable
        if (bg != null) {
            bg.setColor(fill.defaultColor)
            bg.setStroke(strokeWidthPx, stroke.defaultColor)
        }
        chip.setTextColor(textColor)
    }

    private fun bindTierChip(
        chip: TextView,
        holder: ViewHolder,
        group: ModelFamilyGroup,
        tier: ModelInfo,
        activeTier: ModelInfo,
        density: Float,
        palette: ChipPalette,
    ) {
        val ctx = holder.itemView.context
        val slot = chip.parent as? View ?: return
        val tierState = states[tier.id]?.state ?: ModelRowState.NOT_DOWNLOADED
        val label = ModelFamilyGroup.resolveTierLabel(ctx, tier)
        val isActive = tier.id == activeTier.id
        val isSelectedTier = tier.id == currentSelectedId
        val isRetiredTier = tier.retired
        val isUpdateTier = !tier.retired && tierState == ModelRowState.UPDATE_AVAILABLE
        val isReadyTier = !tier.retired && tierState == ModelRowState.READY

        if (chip.text?.toString() != label) {
            chip.text = label
        }
        val naturalPx = (chip.paint.measureText(label) + dp(ctx, 18f)).toInt()
        val slotLp = slot.layoutParams as? ChipGridLayout.LayoutParams
        if (slotLp != null && slotLp.naturalWidthPx != naturalPx) {
            slotLp.naturalWidthPx = naturalPx
            slot.requestLayout()
        }
        val stroke1 = dp(ctx, 1f).coerceAtLeast(1)
        when {
            isRetiredTier && isSelectedTier ->
                applyTierChipStyle(chip, palette.warnActiveBg, palette.warnText, palette.warnActiveStroke, stroke1)
            isRetiredTier ->
                applyTierChipStyle(chip, palette.warnInactiveBg, palette.warnText, palette.warnInactiveStroke, stroke1)
            isUpdateTier && isSelectedTier ->
                applyTierChipStyle(chip, palette.updateActiveBg, palette.updateText, palette.updateActiveStroke, stroke1)
            isUpdateTier ->
                applyTierChipStyle(chip, palette.updateInactiveBg, palette.updateText, palette.updateInactiveStroke, stroke1)
            isReadyTier && isSelectedTier ->
                applyTierChipStyle(chip, palette.readyActiveBg, palette.readyText, palette.readyActiveStroke, stroke1)
            isReadyTier ->
                applyTierChipStyle(chip, palette.readyInactiveBg, palette.readyText, palette.readyInactiveStroke, stroke1)
            isSelectedTier ->
                applyTierChipStyle(chip, palette.activeBg, palette.activeText, palette.activeStroke, stroke1)
            isActive ->
                applyTierChipStyle(chip, palette.activeBg, palette.activeText, palette.inactiveStroke, stroke1)
            else ->
                applyTierChipStyle(chip, palette.inactiveBg, palette.inactiveText, palette.inactiveStroke, stroke1)
        }
        chip.setOnClickListener {
            val clickedPos = holder.bindingAdapterPosition
            if (clickedPos == RecyclerView.NO_POSITION) return@setOnClickListener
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

    private fun clearTierChips(holder: ViewHolder) {
        holder.tierChipViews.clear()
        holder.boundChipFamilyId = null
        holder.boundTierIds = emptyList()
        holder.chipGroupTiers.removeAllViews()
    }

    private fun applyDescription(holder: ViewHolder, familyId: String, newText: String) {
        val tv = holder.tvDesc
        val oldText = tv.text?.toString().orEmpty()
        val sameFamily = holder.boundChipFamilyId == familyId
        holder.descAnimator?.cancel()
        holder.descAnimator = null
        if (!sameFamily || oldText == newText || !tv.isLaidOut || tv.width <= 0) {
            val lp = tv.layoutParams
            if (lp != null && lp.height != ViewGroup.LayoutParams.WRAP_CONTENT) {
                lp.height = ViewGroup.LayoutParams.WRAP_CONTENT
                tv.layoutParams = lp
            }
            tv.text = newText
            return
        }
        val oldHeight = tv.height
        val widthSpec = View.MeasureSpec.makeMeasureSpec(tv.width, View.MeasureSpec.EXACTLY)
        val heightSpec = View.MeasureSpec.makeMeasureSpec(0, View.MeasureSpec.UNSPECIFIED)
        tv.text = newText
        tv.measure(widthSpec, heightSpec)
        val newHeight = tv.measuredHeight
        val lp = tv.layoutParams
        if (newHeight == oldHeight) {
            lp.height = ViewGroup.LayoutParams.WRAP_CONTENT
            tv.layoutParams = lp
            return
        }
        lp.height = oldHeight
        tv.layoutParams = lp
        val animator = ValueAnimator.ofInt(oldHeight, newHeight)
        animator.duration = 180L
        animator.interpolator = DecelerateInterpolator()
        animator.addUpdateListener { value ->
            val height = value.animatedValue as Int
            val params = tv.layoutParams
            if (params.height != height) {
                params.height = height
                tv.layoutParams = params
            }
        }
        animator.addListener(object : android.animation.AnimatorListenerAdapter() {
            override fun onAnimationEnd(animation: android.animation.Animator) {
                if (holder.descAnimator === animation) {
                    holder.descAnimator = null
                    val params = tv.layoutParams
                    params.height = ViewGroup.LayoutParams.WRAP_CONTENT
                    tv.layoutParams = params
                }
            }
        })
        holder.descAnimator = animator
        animator.start()
    }

    override fun onViewRecycled(holder: ViewHolder) {
        holder.descAnimator?.cancel()
        holder.descAnimator = null
        holder.tvDesc.layoutParams?.let { lp ->
            if (lp.height != ViewGroup.LayoutParams.WRAP_CONTENT) {
                lp.height = ViewGroup.LayoutParams.WRAP_CONTENT
                holder.tvDesc.layoutParams = lp
            }
        }
        holder.progressAnimator?.cancel()
        holder.progressAnimator = null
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
        val validIds = newModels.mapTo(HashSet()) { it.id }
        progressShownByModel.keys.retainAll(validIds)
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
            holder.progress.setProgressCompat((fraction * 100f).toInt().coerceIn(0, 100), true)
            holder.tvState.text = message ?: holder.itemView.context.getString(R.string.status_downloading)
            val actionsVisibility = if (canStop) View.VISIBLE else View.GONE
            holder.btnPauseDownload.visibility = actionsVisibility
            holder.btnCancelDownload.visibility = actionsVisibility
            syncActionSlots(holder)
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
                tv.setTextColor(ContextCompat.getColor(ctx, R.color.model_card_text_tertiary))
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
