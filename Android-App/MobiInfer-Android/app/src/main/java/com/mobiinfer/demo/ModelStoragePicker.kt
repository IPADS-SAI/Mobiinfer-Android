package com.mobiinfer.demo

import android.content.ActivityNotFoundException
import android.content.Intent
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Environment
import android.provider.Settings
import android.text.format.Formatter
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.lifecycle.DefaultLifecycleObserver
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleOwner
import androidx.lifecycle.lifecycleScope
import com.google.android.material.dialog.MaterialAlertDialogBuilder
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File

/** Shared first-download and Settings flow. Only a verified POSIX directory is saved. */
internal class ModelStoragePicker(private val activity: AppCompatActivity) {
    private val legacy get() = ModelStorage.defaultRoot(activity)
    private var completion: CompletableDeferred<Boolean>? = null
    private var dialog: AlertDialog? = null
    private var busy = false
    private var awaitingFolder = false
    private var pendingPermissionPath: String? = null
    private var onChanged: () -> Unit = {}

    private val folderPicker = activity.registerForActivityResult(ActivityResultContracts.OpenDocumentTree()) { uri ->
        if (!awaitingFolder) return@registerForActivityResult
        awaitingFolder = false
        activity.lifecycleScope.launch {
            val directory = if (uri == null) null else withContext(Dispatchers.IO) {
                ModelStoragePathResolver.fromTreeUri(
                    uri.toString(),
                    primaryRoot = Environment.getExternalStorageDirectory(),
                    secondaryRoot = { id ->
                        File("/storage", id).takeIf {
                            Environment.getExternalStorageState(it) == Environment.MEDIA_MOUNTED
                        }
                    },
                )
            }
            if (directory is ModelStoragePathResolver.Result.Rejected) showError(directory.error)
            showOptions((directory as? ModelStoragePathResolver.Result.Directory)?.file)
        }
    }

    private val permissionSettings =
        activity.registerForActivityResult(ActivityResultContracts.StartActivityForResult()) {
            val path = pendingPermissionPath ?: return@registerForActivityResult
            pendingPermissionPath = null
            if (Build.VERSION.SDK_INT >= 30 && Environment.isExternalStorageManager()) {
                apply(File(path), allowPermissionRequest = false)
            } else {
                toast(R.string.model_storage_permission_denied)
                showOptions(File(path))
            }
        }

    fun restore(onChanged: () -> Unit = {}) {
        this.onChanged = onChanged
        activity.lifecycle.addObserver(object : DefaultLifecycleObserver {
            override fun onDestroy(owner: LifecycleOwner) {
                finish(false)
            }
        })
        val registry = activity.savedStateRegistry
        val saved = registry.consumeRestoredStateForKey(STATE_KEY)
        awaitingFolder = saved?.getBoolean("folder") == true
        pendingPermissionPath = saved?.getString("permission")
        busy = awaitingFolder || pendingPermissionPath != null
        registry.registerSavedStateProvider(STATE_KEY) {
            Bundle().apply {
                putBoolean("folder", awaitingFolder)
                putString("permission", pendingPermissionPath)
            }
        }
    }

    suspend fun ensureConfirmed(): Boolean {
        if (ModelPrefsStore.isModelStorageConfirmed(activity)) return true
        if (busy) return false
        if (!activity.lifecycle.currentState.isAtLeast(Lifecycle.State.RESUMED)) return false
        val result = CompletableDeferred<Boolean>()
        completion = result
        busy = true
        showOptions()
        try {
            return result.await()
        } finally {
            if (completion === result) finish(false)
        }
    }

    fun openSettings() {
        if (busy) return
        busy = true
        showOptions()
    }

    fun activeDescription(): String = describe(ModelStorage.activeRoot(activity))

    private fun describe(directory: File): String {
        val existing = when {
            directory.isDirectory -> directory
            directory == legacy.canonicalFile -> legacy.parentFile?.takeIf(File::isDirectory)
            else -> null
        }
        val space = if (existing == null) {
            activity.getString(R.string.model_storage_space_unknown)
        } else {
            activity.getString(
                R.string.model_storage_free,
                Formatter.formatShortFileSize(activity, existing.usableSpace),
            )
        }
        return activity.getString(R.string.model_storage_path_space, directory.path, space)
    }

    private fun showOptions(custom: File? = null) {
        activity.lifecycleScope.launch {
            val firstDownload = completion != null
            val (labels, paths, selected) = withContext(Dispatchers.IO) {
                val active = ModelStorage.activeRoot(activity)
                val options = linkedMapOf(
                    legacy.canonicalFile to if (active.canonicalFile == legacy.canonicalFile || firstDownload) {
                        R.string.model_storage_default
                    } else {
                        R.string.model_storage_reset
                    },
                )
                activity.getExternalFilesDirs(null).filterNotNull()
                    .filter { Environment.getExternalStorageState(it) == Environment.MEDIA_MOUNTED }
                    .map { it.canonicalFile }
                    .forEach { if (it !in options) options[it] = R.string.model_storage_external }
                val candidate = custom ?: active.canonicalFile
                if (candidate !in options) options[candidate] = R.string.model_storage_custom
                val labels = options.map { (path, label) ->
                    activity.getString(R.string.model_storage_option, activity.getString(label), describe(path))
                }
                Triple(labels + activity.getString(R.string.model_storage_browse), options.keys.toList(),
                    options.keys.indexOf(candidate))
            }
            if (!busy || activity.isFinishing || activity.isDestroyed) return@launch
            var selection = selected
            var continuing = false
            val picker = MaterialAlertDialogBuilder(activity)
                .setCustomTitle(activity.layoutInflater.inflate(R.layout.dialog_model_storage_title, null))
                .setSingleChoiceItems(labels.toTypedArray(), selected) { ui, which ->
                    if (which < paths.size) {
                        selection = which
                    } else {
                        continuing = true
                        ui.dismiss()
                        awaitingFolder = true
                        try {
                            folderPicker.launch(null)
                        } catch (_: ActivityNotFoundException) {
                            awaitingFolder = false
                            toast(R.string.model_storage_picker_unavailable)
                            showOptions(custom)
                        }
                    }
                }
                .setNegativeButton(R.string.cancel, null)
                .setPositiveButton(R.string.confirm) { _, _ ->
                    continuing = true
                    apply(paths[selection])
                }
                .create()
            picker.setOnDismissListener {
                if (dialog === picker) dialog = null
                if (!continuing) finish(false)
            }
            dialog = picker
            picker.show()
        }
    }

    private fun apply(directory: File, allowPermissionRequest: Boolean = true) {
        activity.lifecycleScope.launch {
            val needsPermission = withContext(Dispatchers.IO) {
                ModelStoragePathResolver.requiresAllFilesAccess(
                    directory, listOf(activity.filesDir) + activity.getExternalFilesDirs(null).filterNotNull(),
                    Build.VERSION.SDK_INT,
                )
            }
            if (Build.VERSION.SDK_INT >= 30 && needsPermission && !Environment.isExternalStorageManager()) {
                if (allowPermissionRequest) explainPermission(directory) else {
                    toast(R.string.model_storage_permission_denied)
                    showOptions(directory)
                }
                return@launch
            }
            val result = withContext(Dispatchers.IO) {
                val canonical = ModelStoragePathResolver.fromPosixPath(directory.path)
                if (canonical is ModelStoragePathResolver.Result.Directory && canonical.file == directory) {
                    ModelStoragePathResolver.probe(directory)
                } else {
                    ModelStoragePathResolver.Result.Rejected(ModelStoragePathResolver.Error.INVALID_PATH)
                }
            }
            when (result) {
                is ModelStoragePathResolver.Result.Rejected -> {
                    showError(result.error)
                    showOptions(directory)
                }
                is ModelStoragePathResolver.Result.Directory -> {
                    val saved = withContext(Dispatchers.IO) {
                        ModelPrefsStore.confirmModelStorage(ModelPrefsStore.prefs(activity), result.file, legacy)
                    }
                    if (saved) {
                        onChanged()
                        finish(true)
                    } else {
                        toast(R.string.model_storage_save_failed)
                        finish(false)
                    }
                }
            }
        }
    }

    private fun explainPermission(directory: File) {
        val explanation = MaterialAlertDialogBuilder(activity)
            .setTitle(R.string.model_storage_title)
            .setMessage(R.string.model_storage_permission_message)
            .setNegativeButton(R.string.cancel) { _, _ -> showOptions(directory) }
            .setPositiveButton(R.string.model_storage_open_settings) { _, _ -> openPermissionSettings(directory) }
            .create()
        explanation.setOnCancelListener { showOptions(directory) }
        dialog = explanation
        explanation.show()
    }

    private fun openPermissionSettings(directory: File) {
        pendingPermissionPath = directory.path
        val appSettings = Intent(
            Settings.ACTION_MANAGE_APP_ALL_FILES_ACCESS_PERMISSION, Uri.fromParts("package", activity.packageName, null),
        )
        try {
            permissionSettings.launch(appSettings)
        } catch (_: ActivityNotFoundException) {
            try {
                permissionSettings.launch(Intent(Settings.ACTION_MANAGE_ALL_FILES_ACCESS_PERMISSION))
            } catch (_: ActivityNotFoundException) {
                pendingPermissionPath = null
                toast(R.string.model_storage_picker_unavailable)
                showOptions(directory)
            }
        }
    }

    private fun finish(confirmed: Boolean) {
        busy = false
        val current = dialog
        dialog = null
        val waiting = completion
        completion = null
        current?.dismiss()
        waiting?.complete(confirmed)
    }

    private fun toast(message: Int) = Toast.makeText(activity, message, Toast.LENGTH_LONG).show()

    private fun showError(error: ModelStoragePathResolver.Error) = toast(when (error) {
        ModelStoragePathResolver.Error.UNSUPPORTED_PROVIDER -> R.string.model_storage_unsupported_provider
        ModelStoragePathResolver.Error.INVALID_PATH -> R.string.model_storage_invalid_path
        ModelStoragePathResolver.Error.VOLUME_UNAVAILABLE -> R.string.model_storage_volume_unavailable
        ModelStoragePathResolver.Error.NOT_DIRECTORY -> R.string.model_storage_not_directory
        ModelStoragePathResolver.Error.NOT_WRITABLE -> R.string.model_storage_not_writable
    })

    private companion object {
        const val STATE_KEY = "model_storage_picker"
    }
}
