package com.mobiinfer.demo

import android.content.Context
import androidx.annotation.RequiresApi
import androidx.core.content.edit
import com.mobiinfer.demo.tools.LinuxShellTool
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.job
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.io.EOFException
import java.io.File
import java.io.InputStream
import java.nio.file.FileVisitResult
import java.nio.file.Files
import java.nio.file.LinkOption.NOFOLLOW_LINKS
import java.nio.file.Path
import java.nio.file.SimpleFileVisitor
import java.nio.file.StandardCopyOption.ATOMIC_MOVE
import java.nio.file.attribute.BasicFileAttributes
import java.util.TimeZone
import java.util.zip.GZIPInputStream

/** Manual and in-app agent commands share the same app UID, workspace and single execution slot. */
@RequiresApi(26)
internal object LinuxShellRuntime {
    private fun base(context: Context) = context.noBackupFilesDir.toPath().resolve("linux-shell")

    private val installation = Mutex()
    private fun image(context: Context) = LinuxShellImage(context.assets.open("linux-shell/image.properties"))
    private fun root(context: Context) = base(context).resolve(image(context).version)
    private fun prefs(context: Context) = context.getSharedPreferences("linux-shell", Context.MODE_PRIVATE)

    fun enabled(context: Context) = prefs(context).getBoolean("enabled", false)

    // The ordinary grant is tied to this image. Automatic approval lives only in memory.
    // Each change invalidates the exact grant held by a pending dialog or multi-round turn.
    private var grant: LinuxShellTool? = null
    private var running: Job? = null
    private var runningForAgent = false

    @Synchronized
    fun setEnabled(context: Context, enabled: Boolean) {
        prefs(context).edit {
            putBoolean("enabled", enabled)
            if (!enabled) remove("agentImage")
        }
        if (!enabled) {
            grant = null
            running?.cancel()
        }
    }

    @Synchronized
    fun agentTool(context: Context): LinuxShellTool? {
        grant?.let { return it }
        val version = prefs(context).getString("agentImage", null) ?: return null
        if (!enabled(context) || version != image(context).version || !installed(context)) return null
        return newGrant(context, automatic = false)
    }

    @Synchronized
    fun setAgentEnabled(context: Context, enabled: Boolean) {
        if (enabled && (!enabled(context) || !installed(context))) return
        if (runningForAgent) running?.cancel()
        grant = null
        prefs(context).edit {
            if (enabled) putString("agentImage", image(context).version) else remove("agentImage")
        }
    }

    @Synchronized
    fun setAutomatic(context: Context, enabled: Boolean) {
        val current = agentTool(context) ?: return
        if (current.automatic == enabled) return
        if (runningForAgent) running?.cancel()
        newGrant(context, enabled)
    }

    private fun newGrant(context: Context, automatic: Boolean): LinuxShellTool {
        val app = context.applicationContext
        return LinuxShellTool(automatic) { command, timeoutMs ->
            execute(app, command, timeoutMs, this)
        }.also { grant = it }
    }

    suspend fun execute(
        context: Context,
        command: String,
        timeoutMs: Long = LinuxShellCommand.TIMEOUT_SECONDS * 1000L,
        agent: LinuxShellTool? = null,
        onOutput: (LinuxShellCommand.Output) -> Unit = {},
    ): LinuxShellCommand.Result? = coroutineScope {
        val job = coroutineContext.job
        synchronized(this@LinuxShellRuntime) {
            if (running != null || !enabled(context) || (agent != null && agent !== grant)) {
                return@coroutineScope null
            }
            running = job
            runningForAgent = agent != null
        }
        try {
            LinuxShellCommand.run(command, {
                // Serialize launch with revocation, including the dispatch to the IO thread.
                synchronized(this@LinuxShellRuntime) {
                    job.ensureActive()
                    start(context, it)
                }
            }, timeoutMs, onOutput)
        } finally {
            synchronized(this@LinuxShellRuntime) {
                running = null
                runningForAgent = false
            }
        }
    }

    private fun complete(root: Path) = Files.isDirectory(root, NOFOLLOW_LINKS) &&
        Files.isDirectory(root.resolve("bin"), NOFOLLOW_LINKS) &&
        Files.isRegularFile(root.resolve("bin/busybox"), NOFOLLOW_LINKS) &&
        Files.isRegularFile(root.resolve("bin/sh"))

    /** Checking the switch or opening settings never starts a network request. */
    fun installed(context: Context) = complete(root(context))

    suspend fun prepare(
        context: Context,
        fixture: InputStream? = null,
        progress: (Int) -> Unit = {},
    ) = withContext(Dispatchers.IO) {
        installation.withLock {
            val dir = base(context)
            for (path in listOf(dir, dir.resolve("work"), dir.resolve("tmp"))) {
                if (!Files.exists(path, NOFOLLOW_LINKS)) Files.createDirectory(path)
                check(Files.isDirectory(path, NOFOLLOW_LINKS))
            }
            val spec = image(context)
            val destination = dir.resolve(spec.version)
            if (complete(destination)) return@withLock
            check(!Files.exists(destination, NOFOLLOW_LINKS))
            // A Chinese UI may be used overseas. Reuse the updater’s mainland zone list only.
            val domestic = ApkMirrorSelector.isLikelyChinaLocaleOrTimezone(null, TimeZone.getDefault().id)
            val bytes = if (fixture != null) spec.verified(fixture, progress) else spec.download(domestic, progress)
            ensureActive()
            context.assets.open("linux-shell/image.tsv").use {
                LinuxRootfs.install(it, bytes.inputStream(), destination)
            }
            check(complete(destination))
        }
    }

    fun start(context: Context, command: String): Process {
        check(enabled(context))
        require(LinuxShellCommand.isValid(command))
        val dir = base(context)
        val libs = File(context.applicationInfo.nativeLibraryDir)
        val launcher = libs.resolve("libmobilinux-start.so")
        val proot = libs.resolve("libmobishell.so")
        val loader = libs.resolve("libmobilinux-loader.so")
        check(launcher.canExecute() && proot.canExecute() && loader.canExecute())
        // Use the APK's launcher and loader. No host shell, inherited credentials,
        // shared storage or host /proc. Documents stay in work across rootfs updates.
        val process = ProcessBuilder(
            launcher.path, android.os.Process.myPid().toString(),
            proot.path, "--kill-on-exit", "-0", "-r", root(context).toString(),
            "-b", dir.resolve("work").toString() + ":/workspace",
            "-b", "/dev/null", "-b", "/dev/zero", "-b", "/dev/urandom",
            "-w", "/workspace", "/bin/sh", "-c", command,
        ).directory(dir.toFile()).redirectErrorStream(true)
        process.environment().apply {
            clear()
            put("PROOT_TMP_DIR", dir.resolve("tmp").toString())
            put("PROOT_LOADER", loader.path)
            put("HOME", "/workspace")
            put("PATH", "/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin")
            put("TMPDIR", "/tmp")
            put("TERM", "dumb")
            put("LANG", "C.UTF-8")
        }
        return process.start()
    }
}

/** Only APK-signed index entries supply paths, sizes and modes. The network supplies file bytes. */
@RequiresApi(26)
internal object LinuxRootfs {
    suspend fun install(index: InputStream, archive: InputStream, destination: Path) {
        val stage = Files.createTempDirectory(destination.parent, ".install-")
        try {
            GZIPInputStream(archive.buffered()).use { data ->
                index.bufferedReader().use { rows -> extract(rows.lineSequence(), data, stage) }
            }
            check(Files.isDirectory(stage.resolve("bin"), NOFOLLOW_LINKS))
            check(Files.isRegularFile(stage.resolve("bin/busybox"), NOFOLLOW_LINKS))
            check(Files.readSymbolicLink(stage.resolve("bin/sh")).toString() == "busybox")
            currentCoroutineContext().ensureActive()
            Files.move(stage, destination, ATOMIC_MOVE)
        } finally {
            if (Files.exists(stage, NOFOLLOW_LINKS)) {
                // walkFileTree never follows symlinks unless explicitly requested.
                Files.walkFileTree(stage, object : SimpleFileVisitor<Path>() {
                    override fun visitFile(file: Path, attrs: BasicFileAttributes): FileVisitResult {
                        Files.delete(file)
                        return FileVisitResult.CONTINUE
                    }

                    override fun postVisitDirectory(dir: Path, exc: java.io.IOException?): FileVisitResult {
                        if (exc != null) throw exc
                        Files.delete(dir)
                        return FileVisitResult.CONTINUE
                    }
                })
            }
        }
    }

    private suspend fun extract(rows: Sequence<String>, data: InputStream, stage: Path) {
        val links = mutableListOf<Pair<Path, Path>>()
        var position = 0
        val buffer = ByteArray(32 * 1024)
        for (line in rows) {
            currentCoroutineContext().ensureActive()
            val entry = line.split('\t')
            val name = entry[1]
            require(name.split('/').none { it.isBlank() || it == "." || it == ".." })
            val file = stage.resolve(name)
            when (entry[0]) {
                "dir" -> Files.createDirectory(file)
                "bin", "file" -> {
                    val offset = entry[2].toInt()
                    val length = entry[3].toInt()
                    require(offset >= position && length >= 0 && offset.toLong() + length <= 32L * 1024 * 1024)
                    while (position < offset) {
                        val skipped = data.skip((offset - position).toLong()).toInt()
                        if (skipped <= 0) throw EOFException()
                        position += skipped
                    }
                    Files.newOutputStream(file, java.nio.file.StandardOpenOption.CREATE_NEW).use { out ->
                        while (position < offset + length) {
                            val count = data.read(buffer, 0, minOf(buffer.size, offset + length - position))
                            if (count <= 0) throw EOFException()
                            out.write(buffer, 0, count)
                            position += count
                        }
                    }
                    if (entry[0] == "bin") check(file.toFile().setExecutable(true, true))
                }
                "link" -> {
                    val target = file.fileSystem.getPath(entry[2])
                    require(!target.isAbsolute && file.parent.resolve(target).normalize().startsWith(stage))
                    links.add(file to target)
                }
                else -> error("Invalid Linux image entry")
            }
        }
        // No archive entry can redirect later file writes through a symlink.
        for ((file, target) in links) {
            check(Files.isDirectory(file.parent, NOFOLLOW_LINKS))
            Files.createSymbolicLink(file, target)
        }
    }
}
