package com.mobiinfer.demo

import com.mobiinfer.demo.ModelStoragePathResolver.Error
import com.mobiinfer.demo.ModelStoragePathResolver.Result
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File

class ModelStoragePathResolverTest {
    @get:Rule val temp = TemporaryFolder()

    private val tree = "content://com.android.externalstorage.documents/tree/"

    @Test fun mapsPrimaryRootAndEncodedFolderNames() {
        assertEquals(File("/storage/emulated/0"), directory(ModelStoragePathResolver.fromTreeUri(tree + "primary:")))
        assertEquals(
            File("/storage/emulated/0/Download/models"),
            directory(ModelStoragePathResolver.fromTreeUri(tree + "primary:Download%2Fmodels%2F/")),
        )
        assertEquals(
            File("/storage/emulated/0/Download/New models+%2F/模型"),
            directory(ModelStoragePathResolver.fromTreeUri(tree + "primary%3ADownload%2FNew%20models+%252F%2F%E6%A8%A1%E5%9E%8B")),
        )
    }

    @Test fun mapsMountedSecondaryVolumesAndRejectsUnavailableOnes() {
        val sd = temp.newFolder("ABCD-1234")
        val uri = tree + "ABCD-1234%3AModels%2FGGUF"
        assertEquals(File(sd, "Models/GGUF"), directory(ModelStoragePathResolver.fromTreeUri(uri) { id ->
            sd.takeIf { it.name == id }
        }))
        assertEquals(Result.Rejected(Error.VOLUME_UNAVAILABLE), ModelStoragePathResolver.fromTreeUri(uri) { null })
    }

    @Test fun rejectsVirtualAndUnknownDocumentProviders() {
        for (authority in listOf(
            "com.google.android.apps.docs.storage",
            "com.android.providers.downloads.documents",
            "com.android.providers.media.documents",
            "unknown.documents",
        )) {
            assertEquals(
                Result.Rejected(Error.UNSUPPORTED_PROVIDER),
                ModelStoragePathResolver.fromTreeUri("content://$authority/tree/primary%3AModels"),
            )
        }
    }

    @Test fun rejectsTraversalRelativePathsAndNulBytes() {
        for (id in listOf("primary%3A..%2FModels", "primary%3A%2FModels", "primary%3Afoo%00bar", "..%3AModels")) {
            assertEquals(Result.Rejected(Error.INVALID_PATH), ModelStoragePathResolver.fromTreeUri(tree + id))
        }
        for (path in listOf("models/weights", "/models/../weights", "/models/\u0000weights", "")) {
            assertEquals(Result.Rejected(Error.INVALID_PATH), ModelStoragePathResolver.fromPosixPath(path))
        }
    }

    @Test fun canonicalizesAndProbesRealDirectoriesWithoutLeavingFiles() {
        val directory = directory(ModelStoragePathResolver.fromPosixPath("${temp.root}/./nested/models/"))
        assertEquals(File(temp.root.canonicalFile, "nested/models"), directory)
        assertFalse(directory.exists())
        assertEquals(Result.Directory(directory), ModelStoragePathResolver.probe(directory))
        assertTrue(directory.isDirectory)
        assertEquals(emptyList<String>(), directory.list().orEmpty().toList())

        val blocker = temp.newFile()
        assertEquals(Result.Rejected(Error.NOT_DIRECTORY), ModelStoragePathResolver.probe(blocker))
        assertEquals(Result.Rejected(Error.NOT_WRITABLE), ModelStoragePathResolver.probe(File(blocker, "models")))
    }

    @Test fun permissionExemptionsUsePathComponentsOnAndroidElevenAndLater() {
        val internal = temp.newFolder("internal").canonicalFile
        val primary = temp.newFolder("external").canonicalFile
        val sd = temp.newFolder("sd").canonicalFile
        val privateRoots = listOf(internal, primary, sd)
        for (directory in privateRoots.flatMap { listOf(it, File(it, "models")) }) {
            assertFalse(ModelStoragePathResolver.requiresAllFilesAccess(directory, privateRoots, 30))
        }
        val sibling = File(primary.parentFile, "external-other")
        assertFalse(ModelStoragePathResolver.requiresAllFilesAccess(sibling, privateRoots, 29))
        assertTrue(ModelStoragePathResolver.requiresAllFilesAccess(sibling, privateRoots, 30))
    }

    @Test fun resolvesLegacyAndHistoricalFilesWithActivePrecedenceAndResumesInPlace() {
        val active = temp.newFolder("active")
        val legacy = temp.newFolder("legacy")
        val history = temp.newFolder("history")
        val roots = ModelStoragePathResolver.roots(active, legacy, listOf(history, active, legacy, history))
        assertEquals(listOf(active, legacy, history), roots)
        val legacyModel = File(legacy, "chat.gguf").apply { writeText("legacy") }
        File(history, "chat.gguf").writeText("historical copy")
        val accessory = File(history, "tokenizer").apply { writeText("shared") }
        fun find(name: String) = ModelStoragePathResolver.find(roots, { File(it, name) }, File::isFile)
        assertEquals(legacyModel, find("chat.gguf"))
        assertEquals(accessory, find("tokenizer"))
        assertNull(find("new.gguf"))
        fun destination(name: String) = ModelStoragePathResolver.downloadRoot(
            roots, { File(it, "$name.part").isFile }, { File(it, name).isFile },
        )
        assertEquals(active, destination("new.gguf"))
        assertEquals(legacy, destination("chat.gguf"))
        File(history, "new.gguf.part").writeText("partial")
        assertEquals(history, destination("new.gguf"))
        val activeModel = File(active, "chat.gguf").apply { writeText("active copy") }
        assertEquals(activeModel, find("chat.gguf"))
    }

    private fun directory(result: Result): File = (result as Result.Directory).file
}
