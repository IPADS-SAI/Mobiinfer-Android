package com.mobiinfer.demo

import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.ByteArrayOutputStream
import java.nio.file.Files
import java.util.zip.GZIPOutputStream

class LinuxRootfsTest {
    @get:Rule val tmp = TemporaryFolder()
    private val destination get() = tmp.root.toPath().resolve("alpine")
    private val base = listOf(
        "dir/bin" to "",
        "bin/bin/busybox" to "executable",
        "link/bin/sh" to "busybox",
    )

    private fun install(entries: List<Pair<String, String>>) {
        val bytes = ByteArrayOutputStream()
        val rows = mutableListOf<String>()
        GZIPOutputStream(bytes).use { data ->
            var offset = 0
            for ((name, text) in entries) {
                val kind = name.substringBefore('/')
                val path = name.substringAfter('/')
                val fields = when (kind) {
                    "link" -> "\t$text"
                    "bin", "file" -> {
                        val contents = text.toByteArray()
                        data.write(ByteArray(17))
                        offset += 17
                        val fields = "\t$offset\t${contents.size}"
                        data.write(contents)
                        offset += contents.size
                        fields
                    }
                    else -> ""
                }
                rows.add("$kind\t$path$fields")
            }
        }
        runBlocking {
            LinuxRootfs.install(
                rows.joinToString("\n").byteInputStream(),
                bytes.toByteArray().inputStream(),
                destination,
            )
        }
    }

    @Test
    fun rejectsTruncatedPayloadsAndOutOfOrderOrOversizedIndexes() {
        val bytes = ByteArrayOutputStream()
        GZIPOutputStream(bytes).use { it.write(byteArrayOf(1, 2)) }
        for (row in listOf("1\t2", "-1\t1", "0\t-1", "0\t2147483647", "0\t2\nfile\tother\t1\t1")) {
            val index = "dir\tbin\nbin\tbin/busybox\t$row\nlink\tbin/sh\tbusybox"
            assertThrows(Exception::class.java) {
                runBlocking { LinuxRootfs.install(index.byteInputStream(), bytes.toByteArray().inputStream(), destination) }
            }
            assertTrue(tmp.root.list()!!.isEmpty())
        }
    }

    @Test
    fun installsFilesExecutableBitsAndRelativeLinksAsOneDirectory() {
        install(base + listOf(
            "dir/etc" to "",
            "file/etc/alpine-release" to "test",
            "dir/usr" to "",
            "link/usr/shell" to "../bin/busybox",
        ))
        assertEquals(setOf("alpine"), tmp.root.list()!!.toSet())
        assertTrue(Files.isExecutable(destination.resolve("bin/busybox")))
        assertEquals("busybox", Files.readSymbolicLink(destination.resolve("bin/sh")).toString())
        assertEquals("executable", destination.resolve("usr/shell").toFile().readText())
        assertEquals("test", destination.resolve("etc/alpine-release").toFile().readText())
        assertFalse(Files.isExecutable(destination.resolve("etc/alpine-release")))
    }

    @Test
    fun rejectsInvalidArchiveMembersAndCleansEachStageBeforeRetry() {
        for (entry in listOf(
            "unknown/test" to "",
            "file/../outside" to "",
            "file//absolute" to "",
            "file/./alias" to "",
            "link/bin/invalid" to "/absolute",
            "link/bin/invalid" to "../../outside",
        )) {
            assertThrows(Exception::class.java) { install(base + entry) }
            assertEquals(emptyList<String>(), tmp.root.list()!!.toList())
        }
        install(base)
        assertTrue(Files.isSymbolicLink(destination.resolve("bin/sh")))
    }

    @Test
    fun incompleteImageDoesNotPublishOrLeaveFilesBehind() {
        for (invalid in listOf(
            base.dropLast(1),
            base.filterNot { it.first.startsWith("bin/") },
            base.dropLast(1) + ("link/bin/sh" to "missing"),
        )) {
            assertThrows(Exception::class.java) { install(invalid) }
            assertEquals(emptyList<String>(), tmp.root.list()!!.toList())
        }
    }

    @Test
    fun lateFailureDuringLinkCreationPreservesExistingInstallAndWorkspace() {
        install(base)
        val document = tmp.newFile("user-data").apply { writeText("keep me") }
        // The first link is already present when the second one fails.
        assertThrows(Exception::class.java) { install(base + ("link/missing/parent" to "target")) }
        assertEquals("keep me", document.readText())
        assertEquals("executable", destination.resolve("bin/sh").toFile().readText())
        assertEquals(setOf("alpine", "user-data"), tmp.root.list()!!.toSet())
    }
}
