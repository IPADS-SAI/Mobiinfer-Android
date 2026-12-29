package com.mobiinfer.demo

import android.content.Context
import android.net.Uri
import android.provider.DocumentsContract
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import java.io.File
import java.io.IOException

/**
 * Moves a downloaded model from the app-private `files/models/` directory to a
 * public directory tree selected through SAF, keeping the `MobiInfer/` layout
 * so the exported files stay self-describing.
 */
object ModelExternalMoveController {

    sealed class Status {
        data object Idle : Status()
        data class Running(
            val modelId: String,
            val fraction: Float,
            val message: String?,
        ) : Status()
        data class Completed(val modelId: String, val location: String) : Status()
        data class Failed(val modelId: String, val message: String) : Status()
    }

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    private val lock = Any()
    @Volatile
    private var activeJob: kotlinx.coroutines.Job? = null

    private val _status = MutableStateFlow<Status>(Status.Idle)
    val status: StateFlow<Status> = _status.asStateFlow()

    fun runningModelId(): String? =
        (_status.value as? Status.Running)?.modelId

    fun start(context: Context, model: ModelInfo, treeUri: Uri): Boolean {
        val app = context.applicationContext
        synchronized(lock) {
            if (activeJob?.isActive == true) return false
            if (!ModelStorage.modelsExist(app, model)) return false
            _status.value = Status.Running(model.id, 0f, null)
            val job = scope.launch { runMove(app, model, treeUri) }
            activeJob = job
            job.invokeOnCompletion {
                synchronized(lock) {
                    if (activeJob === job) activeJob = null
                }
            }
            return true
        }
    }

    fun acknowledge() {
        synchronized(lock) {
            if (activeJob?.isActive == true) return
            if (_status.value !is Status.Running) _status.value = Status.Idle
        }
    }

    private data class MoveEntry(
        val source: File,
        val segments: List<String>,
        val isSharedExtra: Boolean,
    )

    private suspend fun runMove(app: Context, model: ModelInfo, treeUri: Uri) {
        val modelDir = File(ModelStorage.modelDirFor(app, model))
        val modelFiles = modelDir.walkTopDown()
            .filter { it.isFile && shouldMove(it.name) }
            .toList()
        val sharedEntries = model.extraFiles.mapNotNull { name ->
            if (!shouldMove(name)) return@mapNotNull null
            val f = ModelStorage.extraFilePath(app, name)
            if (f.isFile && f.length() > 0L && !File(f.path + ".part").exists()) f else null
        }
        val entries = modelFiles.map { f ->
            val rel = f.relativeTo(modelDir).invariantSeparatorsPath
            MoveEntry(f, rel.split('/'), isSharedExtra = false)
        } + sharedEntries.map { f ->
            MoveEntry(f, listOf("shared", f.name), isSharedExtra = true)
        }
        val total = entries.sumOf { it.source.length() }
        if (entries.isEmpty() || total <= 0L) {
            _status.value = Status.Failed(model.id, app.getString(R.string.move_external_no_files))
            return
        }

        var targetModelDir: Uri? = null
        val createdSharedDocs = ArrayList<Uri>()
        try {
            val root = DocumentsContract.buildDocumentUriUsingTree(
                treeUri,
                DocumentsContract.getTreeDocumentId(treeUri)
            )
            val base = SafStore.ensureDir(app, root, "MobiInfer")
                ?: throw IOException(app.getString(R.string.move_external_no_dir))
            if (SafStore.findChild(app, base, model.effectiveDirName) != null) {
                throw IOException(
                    app.getString(R.string.move_external_exists, "MobiInfer/${model.effectiveDirName}")
                )
            }
            val targetDir = SafStore.ensureDir(app, base, model.effectiveDirName)
                ?: throw IOException(app.getString(R.string.move_external_no_dir))
            targetModelDir = targetDir

            var copied = 0L
            var lastEmit = 0L
            fun emitProgress(rel: String, force: Boolean = false) {
                val now = System.currentTimeMillis()
                if (!force && now - lastEmit < 500L) return
                lastEmit = now
                val fraction = if (total > 0L) {
                    (copied.toFloat() / total.toFloat()).coerceIn(0f, 1f)
                } else 0f
                _status.value = Status.Running(
                    modelId = model.id,
                    fraction = fraction,
                    message = app.getString(
                        R.string.move_external_progress,
                        (fraction * 100f).toInt().coerceIn(0, 100),
                        rel,
                    ),
                )
            }

            for (entry in entries) {
                currentCoroutineContext().ensureActive()
                val rel = entry.segments.joinToString("/")
                val parent: Uri
                val fileName: String
                if (entry.isSharedExtra) {
                    val sharedDir = SafStore.ensurePath(app, base, listOf("shared"))
                        ?: throw IOException("mkdir failed: $rel")
                    parent = sharedDir
                    fileName = entry.segments.last()
                    val existing = SafStore.findChild(app, sharedDir, fileName)
                    if (existing != null) {
                        val existingSize = SafStore.sizeOf(app, existing)
                        val expected = entry.source.length()
                        if (existingSize < 0L || existingSize == expected) {
                            copied += expected
                            emitProgress(rel, force = true)
                            continue
                        }
                        throw IOException("destination file exists with different size: $rel")
                    }
                } else {
                    val segs = entry.segments
                    parent = if (segs.size == 1) targetDir else {
                        SafStore.ensurePath(app, targetDir, segs.dropLast(1))
                            ?: throw IOException("mkdir failed: $rel")
                    }
                    fileName = segs.last()
                }

                val expected = entry.source.length()
                val doc = SafStore.createFile(app, parent, fileName, SafStore.mimeOf(fileName))
                    ?: throw IOException("create failed: $rel")
                if (entry.isSharedExtra) createdSharedDocs += doc
                try {
                    val out = SafStore.openOut(app, doc)
                        ?: throw IOException("open failed: $rel")
                    entry.source.inputStream().use { input ->
                        out.use { o ->
                            val buf = ByteArray(256 * 1024)
                            while (true) {
                                currentCoroutineContext().ensureActive()
                                val n = input.read(buf)
                                if (n < 0) break
                                o.write(buf, 0, n)
                                copied += n
                                emitProgress(rel)
                            }
                            o.flush()
                        }
                    }
                    val got = SafStore.sizeOf(app, doc)
                    if (got >= 0L && got != expected) {
                        throw IOException("size mismatch: $rel ($got != $expected)")
                    }
                } catch (t: Throwable) {
                    if (entry.isSharedExtra) {
                        SafStore.delete(app, doc)
                        createdSharedDocs.remove(doc)
                    }
                    throw t
                }
                emitProgress(rel, force = true)
            }

            if (modelDir.exists() && !modelDir.deleteRecursively()) {
                throw IOException(app.getString(R.string.move_external_delete_failed))
            }
            ModelStorage.invalidateDigestCacheUnder(app, modelDir)
            ModelStorage.releaseExtraFiles(app, model)
            ModelStorage.invalidateLocalFilesPresence(model.id)

            _status.value = Status.Completed(model.id, "MobiInfer/${model.effectiveDirName}")
        } catch (e: CancellationException) {
            cleanupFailedMove(app, targetModelDir, createdSharedDocs)
            _status.value = Status.Failed(model.id, "cancelled")
            throw e
        } catch (e: Throwable) {
            cleanupFailedMove(app, targetModelDir, createdSharedDocs)
            val msg = e.message?.takeIf { it.isNotBlank() } ?: e.javaClass.simpleName
            _status.value = Status.Failed(model.id, msg)
        }
    }

    private fun cleanupFailedMove(
        app: Context,
        targetModelDir: Uri?,
        createdSharedDocs: List<Uri>,
    ) {
        runCatching { targetModelDir?.let { SafStore.delete(app, it) } }
        for (doc in createdSharedDocs) {
            runCatching { SafStore.delete(app, doc) }
        }
    }

    private fun shouldMove(name: String): Boolean =
        !name.endsWith(".part") && !name.endsWith(".tmp") && name != ".installed"
}