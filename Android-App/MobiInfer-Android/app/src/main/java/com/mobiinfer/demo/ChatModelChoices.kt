package com.mobiinfer.demo

import android.content.Context
import android.view.LayoutInflater
import android.view.View
import android.view.ViewGroup
import android.widget.BaseAdapter
import android.widget.TextView
import androidx.annotation.StringRes
import androidx.core.content.ContextCompat
import androidx.core.view.ViewCompat

internal data class ChatModelChoice(
    val model: ModelInfo,
    val installed: Boolean,
    @StringRes val modality: Int,
    @StringRes val video: Int? = null,
    val isOmni: Boolean = false,
    val supportsDuplex: Boolean = false,
) {
    fun omniBadgeLabel(): String? = when {
        supportsDuplex -> "Omni · Full-Duplex"
        isOmni -> "Omni"
        else -> null
    }
}

internal fun chatModelChoices(
    models: List<ModelInfo>,
    isInstalled: (ModelInfo) -> Boolean,
    hasDiskVision: (ModelInfo) -> Boolean,
    residentModel: ModelInfo? = null,
    residentVision: Boolean = false,
    residentVideo: Boolean = false,
): List<ChatModelChoice> = models.mapNotNull { model ->
    val installed = isInstalled(model)
    if ((model.retired || model.isLocal) && !installed) return@mapNotNull null
    if (model.isImage) return@mapNotNull ChatModelChoice(model, installed, R.string.model_option_image_generation)
    if (model.isTts) return@mapNotNull ChatModelChoice(model, installed, R.string.model_option_speech)

    val isResident = residentModel != null && RuntimeModelCompatibility.sameWeights(model, residentModel)
    val hasVision = if (isResident) {
        residentVision
    } else {
        hasDiskVision(model) || (!installed && model.mmprojFileName != null)
    }
    val video = if (model.supportsVideo) {
        val usable = hasVision && if (isResident) {
            residentVideo
        } else {
            model.isOmni ||
                LlamaPerformanceStatsParser.isVideoUnderstandingVersion(ModelStorage.inferMinicpmvVersion(model))
        }
        if (usable) R.string.model_option_video else R.string.model_option_video_unavailable
    } else {
        null
    }
    ChatModelChoice(
        model = model,
        installed = installed,
        modality = if (hasVision) R.string.model_option_vision else R.string.model_option_text,
        video = video,
        isOmni = model.isOmni,
        supportsDuplex = model.supportsDuplex,
    )
}.sortedByDescending { it.installed }

internal class ChatModelChoiceAdapter(
    private val context: Context,
    private val choices: List<ChatModelChoice>,
    private val selectedId: String,
) : BaseAdapter() {
    override fun getCount(): Int = choices.size

    override fun getItem(position: Int): ChatModelChoice = choices[position]

    override fun getItemId(position: Int): Long = position.toLong()

    override fun getView(position: Int, convertView: View?, parent: ViewGroup): View {
        val row = convertView ?: LayoutInflater.from(context).inflate(R.layout.item_model_option, parent, false)
        val choice = getItem(position)
        val selected = choice.model.id == selectedId
        row.findViewById<View>(R.id.iv_option_check).visibility = if (selected) View.VISIBLE else View.INVISIBLE
        ViewCompat.setStateDescription(row, if (selected) context.getString(R.string.model_option_current) else null)
        row.findViewById<TextView>(R.id.tv_option_text).text = if (choice.model.isLocal) {
            ModelFamilyGroup.localizedDisplayName(context, choice.model)
        } else choice.model.displayName
        val notice = choice.model.currentCompatibility().notice()
        val modalityView = row.findViewById<TextView>(R.id.tv_option_modality)
        val omniBadge = if (notice == null) choice.omniBadgeLabel() else null
        if (omniBadge != null) {
            modalityView.text = "${context.getString(choice.modality)} · $omniBadge"
        } else {
            modalityView.setText(notice ?: choice.modality)
        }
        row.findViewById<TextView>(R.id.tv_option_video).apply {
            val label = choice.video
            visibility = if (label == null) View.GONE else View.VISIBLE
            if (label != null) setText(label)
        }
        row.findViewById<TextView>(R.id.tv_option_storage).apply {
            setText(if (choice.installed) R.string.model_ready_state else R.string.model_option_not_downloaded)
            setBackgroundResource(if (choice.installed) R.drawable.bg_ready_badge else 0)
            setTextColor(
                ContextCompat.getColor(
                    context,
                    if (choice.installed) R.color.settings_ready_badge_text else R.color.on_surface_variant,
                )
            )
        }
        return row
    }
}
