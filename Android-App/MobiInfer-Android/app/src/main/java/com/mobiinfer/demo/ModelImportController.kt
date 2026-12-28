package com.mobiinfer.demo

import android.app.Application
import android.content.ActivityNotFoundException
import android.net.Uri
import android.os.CancellationSignal
import android.view.View
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.ViewModelProvider
import androidx.lifecycle.lifecycleScope
import androidx.lifecycle.repeatOnLifecycle
import androidx.lifecycle.viewModelScope
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/** Retain a pending confirmation or copy across rotation without retaining the activity. */
internal class ModelImportViewModel(application: Application) : AndroidViewModel(application) {
    sealed interface State {
        data object Idle : State
        data class Working(val percent: Int? = null) : State
        data class Confirm(val plan: LocalModelImport.Plan) : State
        data class Problem(val reason: Int, val space: StoragePreflight.SpaceDecision? = null) : State
        data object Complete : State
    }

    val state = MutableStateFlow<State>(State.Idle)
    private val root get() = ModelStorage.importRoot(getApplication())
    private var operation: Job? = null
    private var signal = CancellationSignal()

    fun inspect(uri: Uri, directory: Boolean) {
        clear()
        signal = CancellationSignal()
        val documents = ModelImportDocuments(getApplication<Application>().contentResolver, signal)
        runOperation {
            val plan = documents.inspect(uri, directory)
            if (!LlamaEngine.getActiveBackend().isHexagonNpu && plan.entries.any { it.path.endsWith(".bin", true) }) {
                return@runOperation State.Problem(R.string.local_import_backend)
            }
            val space = LocalModelImport.space(root, plan)
            if (!space.hasEnoughSpace) throw LocalModelImport.NoSpace(space)
            State.Confirm(plan)
        }
    }

    fun confirm(plan: LocalModelImport.Plan) = runOperation {
        val application = getApplication<Application>()
        val work = currentCoroutineContext()
        val checkCancelled = { work.ensureActive() }
        if (plan.direct == null) {
            var lastPercent = -1
            LocalModelImport.copy(root, plan, checkCancelled, onProgress = { written ->
                checkCancelled()
                val percent = (written.toDouble() / plan.bytes * 100).toInt()
                if (percent != lastPercent) {
                    lastPercent = percent
                    // Serialize UI state with clear(). A cancelled copy must not
                    // resurrect its progress dialog or replace a newer import.
                    viewModelScope.launch(Dispatchers.Main.immediate) {
                        if (work.isActive) state.value = State.Working(percent)
                    }
                }
            })
        } else {
            val file = plan.direct
            require(GgufMetadataReader.hasTensorData(file, checkCancelled))
            require(ScannedModelRegistry.directModel(file)?.localFiles?.single() == plan.directVersion)
            checkCancelled()
            ScannedModelRegistry.setReference(application, file, true)
        }
        ScannedModelRegistry.refresh(application)
        State.Complete
    }

    private fun runOperation(block: suspend () -> State) {
        state.value = State.Working()
        operation = viewModelScope.launch {
            try {
                state.value = withContext(Dispatchers.IO) { block() }
            } catch (e: CancellationException) {
                throw e
            } catch (e: LocalModelImport.NoSpace) {
                ensureActive()
                state.value = State.Problem(R.string.local_import_space, e.decision)
            } catch (_: Exception) {
                ensureActive()
                state.value = State.Problem(R.string.local_import_invalid)
            }
        }
    }

    fun clear() {
        operation?.cancel()
        signal.cancel()
        state.value = State.Idle
    }

    override fun onCleared() = clear()
}

internal class ModelImportController(
    private val activity: AppCompatActivity,
    private val refresh: () -> Unit,
) {
    private val model = ViewModelProvider(activity)[ModelImportViewModel::class.java]
    private val filePicker = activity.registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) model.inspect(uri, directory = false)
    }
    private val folderPicker = activity.registerForActivityResult(ActivityResultContracts.OpenDocumentTree()) { uri ->
        if (uri != null) model.inspect(uri, directory = true)
    }
    private var dialog: AlertDialog? = null
    private var showingProgress = false

    init {
        activity.findViewById<View>(R.id.btn_import_model).setOnClickListener {
            AlertDialog.Builder(activity)
                .setTitle(R.string.local_import_title)
                .setItems(arrayOf(activity.getString(R.string.local_import_file), activity.getString(R.string.local_import_folder))) { _, index ->
                    try {
                        if (index == 0) filePicker.launch(arrayOf("*/*")) else folderPicker.launch(null)
                    } catch (_: ActivityNotFoundException) {
                        Toast.makeText(activity, R.string.local_import_picker_missing, Toast.LENGTH_LONG).show()
                    }
                }
                .setNegativeButton(R.string.cancel, null)
                .show()
        }
        activity.lifecycleScope.launch {
            activity.repeatOnLifecycle(Lifecycle.State.STARTED) {
                try {
                    model.state.collect(::render)
                } finally {
                    dialog?.dismiss()
                    dialog = null
                }
            }
        }
    }

    private fun render(state: ModelImportViewModel.State) {
        if (state is ModelImportViewModel.State.Working && state.percent != null && showingProgress && dialog != null) {
            dialog?.setMessage(activity.getString(R.string.local_import_progress, state.percent))
            return
        }
        dialog?.dismiss()
        dialog = null
        showingProgress = state is ModelImportViewModel.State.Working
        val builder = AlertDialog.Builder(activity)
            .setTitle(R.string.local_import_title)
            .setOnCancelListener { model.clear() }
        when (state) {
            ModelImportViewModel.State.Idle -> return
            is ModelImportViewModel.State.Working -> builder
                .setMessage(state.percent?.let { activity.getString(R.string.local_import_progress, it) }
                    ?: activity.getString(R.string.local_import_checking))
                .setNegativeButton(R.string.cancel) { _, _ -> model.clear() }
            is ModelImportViewModel.State.Confirm -> {
                val plan = state.plan
                val message = if (plan.direct == null) R.string.local_import_copy else R.string.local_import_reference
                builder.setMessage(activity.getString(message, plan.label, android.text.format.Formatter.formatFileSize(activity, plan.bytes)))
                    .setPositiveButton(R.string.local_import_confirm) { _, _ -> model.confirm(plan) }
                    .setNegativeButton(R.string.cancel) { _, _ -> model.clear() }
            }
            is ModelImportViewModel.State.Problem -> {
                val message = state.space?.let {
                    activity.getString(state.reason, StoragePreflight.formatStorageSize(it.requiredBytesWithMargin),
                        StoragePreflight.formatStorageSize(it.availableBytes))
                } ?: activity.getString(state.reason)
                builder.setMessage(message).setPositiveButton(R.string.storage_preflight_ok) { _, _ -> model.clear() }
            }
            ModelImportViewModel.State.Complete -> {
                model.clear()
                refresh()
                Toast.makeText(activity, R.string.local_import_complete, Toast.LENGTH_SHORT).show()
                return
            }
        }
        dialog = builder.show()
    }
}
