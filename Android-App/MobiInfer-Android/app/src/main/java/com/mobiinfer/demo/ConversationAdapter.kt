package com.mobiinfer.demo

import android.graphics.Typeface
import android.view.LayoutInflater
import android.view.View
import android.view.ViewGroup
import android.widget.CheckBox
import android.widget.ImageButton
import android.widget.TextView
import androidx.core.content.ContextCompat
import androidx.recyclerview.widget.RecyclerView
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/** Rows of the conversation drawer, with a separate mode for selecting chats. */
class ConversationAdapter(
    private val onOpen: (ConversationMeta) -> Unit,
    private val onDelete: (ConversationMeta) -> Unit,
    private val onRename: (ConversationMeta) -> Unit,
    private val onSelectionChanged: () -> Unit,
) : RecyclerView.Adapter<ConversationAdapter.VH>() {

    private val items = mutableListOf<ConversationMeta>()
    private var selectedId: String? = null
    private val checkedIds = mutableSetOf<String>()
    var isSelecting = false
        private set
    val checkedCount: Int get() = checkedIds.size
    val allChecked: Boolean get() = items.isNotEmpty() && checkedCount == items.size
    private val fmt = SimpleDateFormat("MM-dd HH:mm", Locale.getDefault())

    fun submit(list: List<ConversationMeta>, selected: String?) {
        items.clear()
        items.addAll(list)
        selectedId = selected
        checkedIds.retainAll(list.mapTo(HashSet()) { it.id })
        if (items.isEmpty()) isSelecting = false
        notifyDataSetChanged()
        onSelectionChanged()
    }

    fun setSelecting(selecting: Boolean) {
        if (isSelecting == selecting || (selecting && items.isEmpty())) return
        isSelecting = selecting
        checkedIds.clear()
        notifyDataSetChanged()
        onSelectionChanged()
    }

    fun toggleAll() {
        if (!isSelecting) return
        if (allChecked) checkedIds.clear() else items.mapTo(checkedIds) { it.id }
        notifyDataSetChanged()
        onSelectionChanged()
    }

    fun checkedConversations(): Set<String> = checkedIds.toSet()

    override fun onCreateViewHolder(parent: ViewGroup, viewType: Int): VH {
        val v = LayoutInflater.from(parent.context)
            .inflate(R.layout.item_conversation, parent, false)
        return VH(v)
    }

    override fun getItemCount() = items.size

    override fun onBindViewHolder(holder: VH, position: Int) = holder.bind(items[position])

    inner class VH(v: View) : RecyclerView.ViewHolder(v) {
        private val title: TextView = v.findViewById(R.id.tv_conv_title)
        private val time: TextView = v.findViewById(R.id.tv_conv_time)
        private val delete: ImageButton = v.findViewById(R.id.btn_conv_delete)
        private val checkbox: CheckBox = v.findViewById(R.id.cb_conv_select)

        fun bind(meta: ConversationMeta) {
            val ctx = itemView.context
            title.text = ConversationStore.displayTitle(meta, ctx.getString(R.string.default_conversation_title))
            time.text = fmt.format(Date(meta.updatedAt))
            val selected = meta.id == selectedId
            itemView.isSelected = selected
            title.setTypeface(null, if (selected) Typeface.BOLD else Typeface.NORMAL)
            title.setTextColor(
                ContextCompat.getColor(
                    ctx,
                    if (selected) R.color.settings_uncensored_on_text else R.color.settings_text_primary,
                )
            )
            delete.visibility = if (isSelecting) View.GONE else View.VISIBLE
            checkbox.visibility = if (isSelecting) View.VISIBLE else View.GONE
            checkbox.setOnCheckedChangeListener(null)
            checkbox.isChecked = meta.id in checkedIds
            checkbox.contentDescription = title.text
            checkbox.setOnCheckedChangeListener { _, checked ->
                if (checked) checkedIds.add(meta.id) else checkedIds.remove(meta.id)
                onSelectionChanged()
            }
            itemView.setOnClickListener {
                if (isSelecting) checkbox.toggle() else onOpen(meta)
            }
            itemView.setOnLongClickListener(if (isSelecting) null else View.OnLongClickListener {
                onRename(meta)
                true
            })
            delete.setOnClickListener { onDelete(meta) }
        }
    }
}
