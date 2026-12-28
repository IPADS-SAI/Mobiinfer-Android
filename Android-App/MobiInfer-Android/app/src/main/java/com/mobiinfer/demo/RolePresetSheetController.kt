package com.mobiinfer.demo

import android.content.ClipData
import android.content.ClipboardManager
import android.content.res.ColorStateList
import android.view.LayoutInflater
import android.view.View
import android.view.ViewGroup
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.core.widget.ImageViewCompat
import androidx.core.widget.NestedScrollView
import com.google.android.material.bottomsheet.BottomSheetBehavior
import com.google.android.material.bottomsheet.BottomSheetDialog
import com.google.android.material.button.MaterialButton
import com.google.android.material.card.MaterialCardView
import com.google.android.material.textfield.TextInputEditText

/**
 * Manages the Role & Character Card Preset BottomSheet, Create/Edit/Import
 * dialogs, and the compact active-role badge inside the chat drawer.
 *
 * Zero-role standard mode (`activeRole == null`) is the default; tapping an
 * already-active role card toggles it off, or the user can tap the header
 * "Clear Role" pill.
 */
internal class RolePresetSheetController(
    private val activity: AppCompatActivity,
    private val onActiveRoleChanged: (RolePreset?) -> Unit,
) {
    private var sheetDialog: BottomSheetDialog? = null
    private var childDialog: AlertDialog? = null
    private var containerCards: LinearLayout? = null
    private var scrollCards: NestedScrollView? = null
    private var btnClearActive: MaterialButton? = null

    private var drawerRoleIcon: ImageView? = null
    private var drawerRoleBadge: TextView? = null

    fun bindDrawerViews(icon: ImageView?, badge: TextView?) {
        drawerRoleIcon = icon
        drawerRoleBadge = badge
        refreshDrawerBadge()
    }

    fun refreshDrawerBadge() {
        val badge = drawerRoleBadge ?: return
        val icon = drawerRoleIcon
        val active = RolePresetStore.getActiveRole(activity)
        if (active != null) {
            badge.text = active.name
            badge.setBackgroundResource(R.drawable.bg_ready_badge)
            badge.setTextColor(ContextCompat.getColor(activity, R.color.settings_ready_badge_text))
            icon?.let {
                ImageViewCompat.setImageTintList(
                    it,
                    ColorStateList.valueOf(ContextCompat.getColor(activity, R.color.primary)),
                )
            }
        } else {
            badge.setText(R.string.role_drawer_none_badge)
            badge.setBackgroundResource(R.drawable.bg_version_pill)
            badge.setTextColor(ContextCompat.getColor(activity, R.color.settings_text_secondary))
            icon?.let {
                ImageViewCompat.setImageTintList(
                    it,
                    ColorStateList.valueOf(ContextCompat.getColor(activity, R.color.settings_text_secondary)),
                )
            }
        }
    }

    fun show() {
        if (activity.isDestroyed || activity.isFinishing) return
        if (sheetDialog?.isShowing == true) {
            renderCards()
            return
        }

        val dialog = BottomSheetDialog(activity)
        val contentView = LayoutInflater.from(activity)
            .inflate(R.layout.sheet_role_presets, null, false)
        dialog.setContentView(contentView)
        dialog.findViewById<View>(com.google.android.material.R.id.design_bottom_sheet)
            ?.setBackgroundColor(android.graphics.Color.TRANSPARENT)

        containerCards = contentView.findViewById(R.id.container_role_cards)
        scrollCards = contentView.findViewById(R.id.scroll_role_cards)
        btnClearActive = contentView.findViewById(R.id.btn_role_clear_active)

        btnClearActive?.setOnClickListener {
            val cleared = RolePresetStore.setActiveRole(activity, null)
            renderCards()
            refreshDrawerBadge()
            onActiveRoleChanged(cleared)
        }
        contentView.findViewById<View>(R.id.btn_role_create).setOnClickListener {
            showEditorDialog(existing = null)
        }
        contentView.findViewById<View>(R.id.btn_role_import_json).setOnClickListener {
            showImportDialog()
        }

        dialog.setOnShowListener {
            val bottomSheet = dialog.findViewById<View>(com.google.android.material.R.id.design_bottom_sheet)
            if (bottomSheet != null) {
                BottomSheetBehavior.from(bottomSheet).apply {
                    skipCollapsed = true
                    state = BottomSheetBehavior.STATE_EXPANDED
                }
            }
        }
        dialog.setOnDismissListener {
            containerCards = null
            scrollCards = null
            btnClearActive = null
            if (sheetDialog === dialog) {
                sheetDialog = null
            }
        }

        sheetDialog = dialog
        renderCards()
        dialog.show()
    }

    fun dismiss() {
        dismissChildDialog()
        val current = sheetDialog
        sheetDialog = null
        containerCards = null
        scrollCards = null
        btnClearActive = null
        if (current?.isShowing == true) {
            try {
                current.dismiss()
            } catch (_: RuntimeException) {
            }
        }
    }

    private fun renderCards() {
        val container = containerCards ?: return
        val scroll = scrollCards
        val allRoles = RolePresetStore.loadAll(activity)
        val activeRole = RolePresetStore.getActiveRole(activity)
        val activeId = activeRole?.id

        btnClearActive?.visibility = if (activeRole != null) View.VISIBLE else View.GONE

        // Bound scroll container height so the bottom sheet stays ergonomic on all screen sizes.
        if (scroll != null) {
            val maxHeightPx = (activity.resources.displayMetrics.heightPixels * 0.56f).toInt()
            val targetHeight = if (allRoles.size >= 4) maxHeightPx else ViewGroup.LayoutParams.WRAP_CONTENT
            if (scroll.layoutParams.height != targetHeight) {
                scroll.layoutParams = scroll.layoutParams.apply { height = targetHeight }
            }
        }

        val inflater = LayoutInflater.from(activity)
        val density = activity.resources.displayMetrics.density
        container.removeAllViews()

        for (role in allRoles) {
            val card = inflater.inflate(R.layout.item_role_preset_card, container, false) as MaterialCardView
            val isActive = role.id == activeId
            card.isSelected = isActive
            card.setCardBackgroundColor(
                ContextCompat.getColor(
                    activity,
                    if (isActive) R.color.settings_card_selected_surface else R.color.settings_card_surface,
                )
            )
            card.strokeColor = ContextCompat.getColor(
                activity,
                if (isActive) R.color.primary else R.color.settings_card_stroke,
            )
            card.strokeWidth = ((if (isActive) 1.5f else 1f) * density).toInt().coerceAtLeast(1)

            card.findViewById<ImageView>(R.id.iv_role_selected).setImageResource(
                if (isActive) R.drawable.ic_radio_on else R.drawable.ic_radio_off
            )
            card.findViewById<TextView>(R.id.tv_role_name).text = role.name

            val typeBadge = card.findViewById<TextView>(R.id.tv_role_type_badge)
            if (role.builtIn) {
                typeBadge.setText(R.string.role_badge_builtin)
                typeBadge.setBackgroundResource(R.drawable.bg_backend_badge)
                typeBadge.setTextColor(ContextCompat.getColor(activity, R.color.settings_backend_badge_text))
            } else {
                typeBadge.setText(R.string.role_badge_custom)
                typeBadge.setBackgroundResource(R.drawable.bg_ready_badge)
                typeBadge.setTextColor(ContextCompat.getColor(activity, R.color.settings_ready_badge_text))
            }

            card.findViewById<View>(R.id.tv_role_active_badge).visibility =
                if (isActive) View.VISIBLE else View.GONE

            val tvTagline = card.findViewById<TextView>(R.id.tv_role_tagline)
            if (role.tagline.isNotBlank()) {
                tvTagline.text = role.tagline
                tvTagline.visibility = View.VISIBLE
            } else {
                tvTagline.visibility = View.GONE
            }

            val tvPreview = card.findViewById<TextView>(R.id.tv_role_prompt_preview)
            tvPreview.text = role.systemPrompt.ifBlank {
                activity.getString(R.string.role_prompt_preview_empty)
            }

            val btnDuplicate = card.findViewById<MaterialButton>(R.id.btn_role_duplicate)
            val btnEdit = card.findViewById<MaterialButton>(R.id.btn_role_edit)
            val btnExport = card.findViewById<MaterialButton>(R.id.btn_role_export)
            val btnDelete = card.findViewById<MaterialButton>(R.id.btn_role_delete)

            if (role.builtIn) {
                btnDuplicate.visibility = View.VISIBLE
                btnExport.visibility = View.VISIBLE
                btnEdit.visibility = View.GONE
                btnDelete.visibility = View.GONE
                btnDuplicate.setOnClickListener { handleDuplicate(role) }
                btnExport.setOnClickListener { handleExport(role) }
            } else {
                btnDuplicate.visibility = View.GONE
                btnEdit.visibility = View.VISIBLE
                btnExport.visibility = View.VISIBLE
                btnDelete.visibility = View.VISIBLE
                btnEdit.setOnClickListener { showEditorDialog(existing = role) }
                btnExport.setOnClickListener { handleExport(role) }
                btnDelete.setOnClickListener { confirmDelete(role) }
            }

            card.setOnClickListener {
                val updated = RolePresetStore.toggleActiveRole(activity, role.id)
                renderCards()
                refreshDrawerBadge()
                onActiveRoleChanged(updated)
            }

            container.addView(card)
        }
    }

    private fun handleDuplicate(source: RolePreset) {
        when (val result = RolePresetStore.duplicateAsCustom(activity, source.id)) {
            is RolePresetStore.SaveResult.Success -> {
                renderCards()
                Toast.makeText(
                    activity,
                    activity.getString(R.string.role_toast_duplicated, result.saved.name),
                    Toast.LENGTH_SHORT,
                ).show()
                showEditorDialog(existing = result.saved)
            }
            is RolePresetStore.SaveResult.Error -> {
                Toast.makeText(activity, saveErrorMessage(result.reason), Toast.LENGTH_SHORT).show()
            }
        }
    }

    private fun handleExport(role: RolePreset) {
        val json = RolePresetStore.exportRoleCardJson(role)
        val msgRes = try {
            val clipboard = checkNotNull(activity.getSystemService(ClipboardManager::class.java))
            clipboard.setPrimaryClip(ClipData.newPlainText(role.name, json))
            R.string.role_toast_exported
        } catch (_: RuntimeException) {
            R.string.role_toast_export_failed
        }
        Toast.makeText(activity, msgRes, Toast.LENGTH_SHORT).show()
    }

    private fun confirmDelete(role: RolePreset) {
        if (activity.isDestroyed || activity.isFinishing) return
        dismissChildDialog()
        val wasActive = RolePresetStore.getActiveRoleId(activity) == role.id
        val dialog = AlertDialog.Builder(activity)
            .setTitle(R.string.role_delete_confirm_title)
            .setMessage(activity.getString(R.string.role_delete_confirm_message, role.name))
            .setPositiveButton(R.string.delete) { _, _ ->
                if (RolePresetStore.deleteCustomRole(activity, role.id)) {
                    renderCards()
                    refreshDrawerBadge()
                    Toast.makeText(
                        activity,
                        activity.getString(R.string.role_toast_deleted, role.name),
                        Toast.LENGTH_SHORT,
                    ).show()
                    if (wasActive) {
                        onActiveRoleChanged(null)
                    }
                }
            }
            .setNegativeButton(R.string.cancel, null)
            .create()
        dialog.setOnDismissListener {
            if (childDialog === dialog) childDialog = null
        }
        childDialog = dialog
        dialog.show()
    }

    private fun showEditorDialog(existing: RolePreset?) {
        if (activity.isDestroyed || activity.isFinishing) return
        dismissChildDialog()

        val view = LayoutInflater.from(activity).inflate(R.layout.dialog_role_preset_editor, null, false)
        val etName = view.findViewById<TextInputEditText>(R.id.et_role_name)
        val etTagline = view.findViewById<TextInputEditText>(R.id.et_role_tagline)
        val etPrompt = view.findViewById<TextInputEditText>(R.id.et_role_system_prompt)
        val etGreeting = view.findViewById<TextInputEditText>(R.id.et_role_greeting)
        val tvError = view.findViewById<TextView>(R.id.tv_role_editor_error)

        if (existing != null) {
            etName.setText(existing.name)
            etTagline.setText(existing.tagline)
            etPrompt.setText(existing.systemPrompt)
            etGreeting.setText(existing.greeting)
        }

        val dialog = AlertDialog.Builder(activity)
            .setTitle(if (existing == null) R.string.role_editor_title_create else R.string.role_editor_title_edit)
            .setView(view)
            .setPositiveButton(R.string.role_editor_save, null)
            .setNegativeButton(R.string.cancel, null)
            .create()

        dialog.setOnShowListener {
            dialog.getButton(AlertDialog.BUTTON_POSITIVE).setOnClickListener {
                val draft = RolePreset(
                    id = existing?.id.orEmpty(),
                    name = etName.text?.toString().orEmpty(),
                    tagline = etTagline.text?.toString().orEmpty(),
                    systemPrompt = etPrompt.text?.toString().orEmpty(),
                    greeting = etGreeting.text?.toString().orEmpty(),
                    builtIn = false,
                )
                when (val result = RolePresetStore.saveCustomRole(activity, draft)) {
                    is RolePresetStore.SaveResult.Success -> {
                        val wasActive = existing != null && RolePresetStore.getActiveRoleId(activity) == existing.id
                        dialog.dismiss()
                        renderCards()
                        refreshDrawerBadge()
                        Toast.makeText(
                            activity,
                            activity.getString(R.string.role_toast_saved, result.saved.name),
                            Toast.LENGTH_SHORT,
                        ).show()
                        if (wasActive) {
                            onActiveRoleChanged(result.saved)
                        }
                    }
                    is RolePresetStore.SaveResult.Error -> {
                        tvError.text = saveErrorMessage(result.reason)
                        tvError.visibility = View.VISIBLE
                    }
                }
            }
        }
        dialog.setOnDismissListener {
            if (childDialog === dialog) childDialog = null
        }
        childDialog = dialog
        dialog.show()
    }

    private fun showImportDialog() {
        if (activity.isDestroyed || activity.isFinishing) return
        dismissChildDialog()

        val view = LayoutInflater.from(activity).inflate(R.layout.dialog_role_preset_import, null, false)
        val etJson = view.findViewById<TextInputEditText>(R.id.et_role_import_json)
        val tvError = view.findViewById<TextView>(R.id.tv_role_import_error)
        view.findViewById<View>(R.id.btn_role_import_paste).setOnClickListener {
            val pasted = try {
                val clipboard = activity.getSystemService(ClipboardManager::class.java)
                clipboard?.primaryClip?.takeIf { it.itemCount > 0 }
                    ?.getItemAt(0)
                    ?.coerceToText(activity)
                    ?.toString()
            } catch (_: RuntimeException) {
                null
            }
            if (pasted.isNullOrBlank()) {
                Toast.makeText(activity, R.string.role_import_clipboard_empty, Toast.LENGTH_SHORT).show()
            } else {
                etJson.setText(pasted)
                tvError.visibility = View.GONE
            }
        }

        val dialog = AlertDialog.Builder(activity)
            .setTitle(R.string.role_import_title)
            .setView(view)
            .setPositiveButton(R.string.role_import_confirm, null)
            .setNegativeButton(R.string.cancel, null)
            .create()

        dialog.setOnShowListener {
            dialog.getButton(AlertDialog.BUTTON_POSITIVE).setOnClickListener {
                val raw = etJson.text?.toString().orEmpty()
                when (val parsed = RolePresetStore.parseImportedRoleCardJson(raw)) {
                    is RolePresetStore.ImportResult.Failure -> {
                        tvError.text = importErrorMessage(parsed.reason)
                        tvError.visibility = View.VISIBLE
                    }
                    is RolePresetStore.ImportResult.Success -> {
                        when (val saved = RolePresetStore.saveCustomRole(activity, parsed.preset)) {
                            is RolePresetStore.SaveResult.Success -> {
                                dialog.dismiss()
                                renderCards()
                                Toast.makeText(
                                    activity,
                                    activity.getString(R.string.role_toast_imported, saved.saved.name),
                                    Toast.LENGTH_SHORT,
                                ).show()
                            }
                            is RolePresetStore.SaveResult.Error -> {
                                tvError.text = saveErrorMessage(saved.reason)
                                tvError.visibility = View.VISIBLE
                            }
                        }
                    }
                }
            }
        }
        dialog.setOnDismissListener {
            if (childDialog === dialog) childDialog = null
        }
        childDialog = dialog
        dialog.show()
    }

    private fun saveErrorMessage(reason: RolePresetStore.SaveError): String = when (reason) {
        RolePresetStore.SaveError.EMPTY_NAME -> activity.getString(R.string.role_error_empty_name)
        RolePresetStore.SaveError.BUILT_IN_READ_ONLY -> activity.getString(R.string.role_error_builtin_readonly)
        RolePresetStore.SaveError.LIMIT_REACHED ->
            activity.getString(R.string.role_error_limit_reached, RolePresetStore.MAX_CUSTOM_ROLES)
    }

    private fun importErrorMessage(reason: RolePresetStore.ImportError): String = when (reason) {
        RolePresetStore.ImportError.EMPTY -> activity.getString(R.string.role_import_error_empty)
        RolePresetStore.ImportError.TOO_LARGE -> activity.getString(R.string.role_import_error_too_large)
        RolePresetStore.ImportError.INVALID_JSON,
        RolePresetStore.ImportError.NOT_AN_OBJECT -> activity.getString(R.string.role_import_error_invalid_json)
        RolePresetStore.ImportError.MISSING_NAME -> activity.getString(R.string.role_import_error_missing_name)
    }

    private fun dismissChildDialog() {
        val current = childDialog
        childDialog = null
        if (current?.isShowing == true) {
            try {
                current.dismiss()
            } catch (_: RuntimeException) {
            }
        }
    }
}
