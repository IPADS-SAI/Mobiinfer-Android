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
import java.io.IOException
import java.io.InputStream
import java.nio.file.FileVisitResult
import java.nio.file.Files
import java.nio.file.LinkOption.NOFOLLOW_LINKS
import java.nio.file.Path
import java.nio.file.SimpleFileVisitor
import java.nio.file.StandardCopyOption.ATOMIC_MOVE
import java.nio.file.attribute.BasicFileAttributes
import java.util.TimeZone
import java.util.UUID
import java.util.concurrent.Callable
import java.util.concurrent.ExecutionException
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.zip.GZIPInputStream

/** Manual and in-app agent commands share the same app UID, workspace and single execution slot. */
@RequiresApi(26)
internal object LinuxShellRuntime {
    private fun base(context: Context) = context.noBackupFilesDir.toPath().resolve("linux-shell")

    private val installation = Mutex()
    @Volatile
    private var cachedImage: LinuxShellImage? = null

    // PR_SET_PDEATHSIG in libmobilinux-start.so binds to the spawning OS thread.
    // Using a single persistent daemon thread prevents Dispatchers.IO thread
    // retirement (60 s idle) from killing long-running commands with SIGKILL (137).
    private val processSpawner: ExecutorService = Executors.newSingleThreadExecutor { runnable ->
        Thread(runnable, "linux-shell-spawner").apply { isDaemon = true }
    }

    private fun image(context: Context): LinuxShellImage = cachedImage ?: synchronized(this) {
        cachedImage ?: LinuxShellImage(context.applicationContext.assets.open("linux-shell/image.properties"))
            .also { cachedImage = it }
    }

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

    /** Checking the switch or opening settings never starts a network request. */
    fun installed(context: Context) = LinuxRootfs.complete(root(context))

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
            if (LinuxRootfs.complete(destination)) {
                LinuxRootfs.cleanupObsoleteRoots(dir, spec.version)
                return@withLock
            }
            if (Files.exists(destination, NOFOLLOW_LINKS)) {
                LinuxRootfs.quarantineAndRemoveCorrupt(destination)
            }
            check(!Files.exists(destination, NOFOLLOW_LINKS))
            // A Chinese UI may be used overseas. Reuse the updater’s mainland zone list only.
            val domestic = ApkMirrorSelector.isLikelyChinaLocaleOrTimezone(null, TimeZone.getDefault().id)
            val bytes = if (fixture != null) spec.verified(fixture, progress) else spec.download(domestic, progress)
            ensureActive()
            context.assets.open("linux-shell/image.tsv").use {
                LinuxRootfs.install(it, bytes.inputStream(), destination)
            }
            check(LinuxRootfs.complete(destination))
            LinuxRootfs.cleanupObsoleteRoots(dir, spec.version)
        }
    }

    internal fun spawnProcess(start: () -> Process): Process {
        val future = processSpawner.submit(Callable { start() })
        return try {
            future.get()
        } catch (e: InterruptedException) {
            Thread.currentThread().interrupt()
            if (!future.cancel(false)) {
                // Queue cleanup on the same single-threaded executor so it runs strictly
                // after the in-flight start() finishes and reaps any spawned child.
                processSpawner.execute {
                    runCatching { future.get().destroyForcibly() }
                }
            }
            throw e
        } catch (e: ExecutionException) {
            throw e.cause ?: e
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
        return spawnProcess { process.start() }
    }
}

/** Only APK-signed index entries supply paths, sizes and modes. The network supplies file bytes. */
@RequiresApi(26)
internal object LinuxRootfs {
    fun complete(root: Path): Boolean = Files.isDirectory(root, NOFOLLOW_LINKS) &&
        Files.isDirectory(root.resolve("bin"), NOFOLLOW_LINKS) &&
        Files.isRegularFile(root.resolve("bin/busybox"), NOFOLLOW_LINKS) &&
        Files.isRegularFile(root.resolve("bin/sh"))

    /**
     * Atomically renames a corrupted or incomplete [destination] to a sibling
     * `.corrupt-<uuid>` path and removes it recursively without following symlinks.
     */
    fun quarantineAndRemoveCorrupt(destination: Path) {
        if (!Files.exists(destination, NOFOLLOW_LINKS)) return
        val parent = destination.parent ?: return
        val trash = parent.resolve(".corrupt-${UUID.randomUUID()}")
        val target = try {
            Files.move(destination, trash, ATOMIC_MOVE)
            trash
        } catch (_: IOException) {
            destination
        }
        deleteRecursivelyNoFollow(target)
    }

    /**
     * Safely removes obsolete older `alpine-*` rootfs directories and leftover
     * `.corrupt-*`/`.install-*` staging directories under [baseDir] without
     * following symlinks, preserving [keepVersion], `work`, and `tmp`.
     */
    fun cleanupObsoleteRoots(baseDir: Path, keepVersion: String) {
        if (!Files.isDirectory(baseDir, NOFOLLOW_LINKS)) return
        val entries = try {
            Files.newDirectoryStream(baseDir).use { it.toList() }
        } catch (_: IOException) {
            return
        }
        for (entry in entries) {
            val name = entry.fileName?.toString() ?: continue
            if (name == keepVersion || name == "work" || name == "tmp") continue
            if (name.startsWith("alpine-") || name.startsWith(".corrupt-") || name.startsWith(".install-")) {
                runCatching { deleteRecursivelyNoFollow(entry) }
            }
        }
    }

    internal fun deleteRecursivelyNoFollow(root: Path) {
        if (!Files.exists(root, NOFOLLOW_LINKS)) return
        if (!Files.isDirectory(root, NOFOLLOW_LINKS)) {
            Files.deleteIfExists(root)
            return
        }
        // walkFileTree never follows symlinks unless FOLLOW_LINKS is explicitly requested.
        Files.walkFileTree(root, object : SimpleFileVisitor<Path>() {
            override fun preVisitDirectory(dir: Path, attrs: BasicFileAttributes): FileVisitResult {
                if (Files.isDirectory(dir, NOFOLLOW_LINKS)) {
                    dir.toFile().apply {
                        setReadable(true, true)
                        setWritable(true, true)
                        setExecutable(true, true)
                    }
                }
                return FileVisitResult.CONTINUE
            }

            override fun visitFile(file: Path, attrs: BasicFileAttributes): FileVisitResult {
                Files.deleteIfExists(file)
                return FileVisitResult.CONTINUE
            }

            override fun postVisitDirectory(dir: Path, exc: IOException?): FileVisitResult {
                if (exc != null) throw exc
                Files.deleteIfExists(dir)
                return FileVisitResult.CONTINUE
            }
        })
    }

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
            if (Files.exists(destination, NOFOLLOW_LINKS) && !complete(destination)) {
                quarantineAndRemoveCorrupt(destination)
            }
            Files.move(stage, destination, ATOMIC_MOVE)
        } finally {
            if (Files.exists(stage, NOFOLLOW_LINKS)) {
                deleteRecursivelyNoFollow(stage)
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
