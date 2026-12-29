package com.mobiinfer.demo

import java.io.File
import java.io.IOException
import java.nio.file.Files
import java.util.UUID
import kotlinx.coroutines.CancellationException
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

class LocalModelImportTest {
    @get:Rule val temp = TemporaryFolder()

    private fun gguf(architecture: String = "llama"): ByteArray =
        GgufBuilder().addString("general.architecture", architecture).build("weight")

    private fun entry(path: String, bytes: ByteArray = gguf()) =
        LocalModelImport.Entry(path, bytes.size.toLong()) { bytes.inputStream() }

    private fun copy(root: File, vararg files: LocalModelImport.Entry): File =
        LocalModelImport.copy(root, LocalModelImport.Plan("model", files.toList()), {}, {}, { Long.MAX_VALUE })

    @Test
    fun restartFindsOnlyPublishedCopyAndRemovingItLeavesSourceAndDownloadsIntact() {
        val source = temp.newFile("local.gguf").apply { writeBytes(gguf()) }
        val imports = temp.newFolder("imported-models")
        val catalog = temp.newFolder("models")
        val siblings = listOf("installed", "downloads/id/payload", "downloads/id/previous").map {
            File(catalog, "$it/local.gguf").apply { parentFile!!.mkdirs(); writeBytes(gguf()) }
        }
        val published = copy(imports, LocalModelImport.Entry(source.name, source.length(), source::inputStream))
        ScannedModelRegistry.clearMetadataCacheForTesting()
        val model = ScannedModelRegistry.scanRoot(imports).single()
        assertTrue(ModelStorage.localModelsExistInRoot(imports, model))
        assertEquals(source.length(), model.installedBytes)
        assertEquals(listOf("installed/local.gguf"), ScannedModelRegistry.scanRoot(catalog).map { it.localRelativePath })
        assertTrue(LocalModelImport.removeCopy(imports, model))
        assertFalse(published.exists())
        assertTrue(ScannedModelRegistry.scanRoot(imports).isEmpty())
        for (file in siblings + source) assertArrayEquals(gguf(), file.readBytes())
    }

    @Test
    fun directFileIsReadOnlyAndCannotBecomeACopyOrOwnItsNeighbors() {
        val source = temp.newFile("user.gguf").apply { writeBytes(gguf()) }
        val plan = LocalModelImport.Plan(source.name, listOf(entry(source.name)), source)
        val model = requireNotNull(ScannedModelRegistry.directModel(source))
        assertEquals(0L, plan.copyBytes)
        assertEquals(model.localFiles.single(), plan.directVersion)
        assertFalse(LocalModelImport.removeCopy(temp.root, model))
        assertThrows(IllegalArgumentException::class.java) {
            LocalModelImport.copy(temp.root, plan, {}, {}, { Long.MAX_VALUE })
        }
        temp.newFile("mmproj-user.gguf").writeBytes(gguf("clip"))
        assertNull(ModelStorage.resolveEffectiveMmprojPath(temp.root, model))
        source.writeBytes(byteArrayOf(1))
        assertFalse(ModelStorage.localModelsExistInRoot(temp.root, model))
        assertNull(ScannedModelRegistry.directModel(source))
    }

    @Test
    fun explicitSingleFileLoadKeepsItsOwnIdentityThroughPublicationReuseAndUnload() {
        // Direct sources never need the app's filesDir or its SharedPreferences.
        val unsafe = sun.misc.Unsafe::class.java.getDeclaredField("theUnsafe").apply {
            isAccessible = true
        }.get(null) as sun.misc.Unsafe
        val context = unsafe.allocateInstance(android.app.Application::class.java) as android.content.Context
        val source = temp.newFile("independent.gguf").apply { writeBytes(gguf()) }
        val selection = ModelInfo.DEFAULT_MODEL
        val before = ScannedModelRegistry.models()
        val binding = LoadedModelBinding()
        fun resolve(file: File, registered: List<ModelInfo> = emptyList()) =
            MainActivityLifecycleGuard.resolveModelForPath(
                file.absolutePath, selection, registered, {
                    if (it.isLocal) ModelStorage.modelPath(context, it) else "/models/installed/selected.gguf"
                }, RuntimeBackend.CPU,
            )

        val direct = requireNotNull(resolve(source))
        assertEquals(ScannedModelRegistry.directModel(source), direct)
        assertTrue(direct.id != selection.id)
        assertTrue(direct.isLocal)
        assertEquals(source.absolutePath, ModelStorage.modelPath(context, direct))
        assertTrue(ModelStorage.modelsExist(context, direct))
        assertNull(binding.model)
        binding.publish(direct)
        assertEquals(direct, binding.model)
        assertTrue(binding.canReuse(context, direct))
        assertFalse(binding.canReuse(context, selection))

        val link = File(temp.root, "staged.gguf")
        Files.createSymbolicLink(link.toPath(), source.toPath())
        assertEquals(direct, resolve(link, listOf(direct)))
        assertNull(resolve(link))
        assertNull(resolve(source, listOf(direct, direct.copy(variant = direct.variant.copy(id = "ambiguous")))))
        assertNull(resolve(temp.newFile("projector.gguf").apply { writeBytes(gguf("clip")) }))
        assertNull(resolve(temp.newFile("draft.gguf").apply { writeBytes(gguf("dspark")) }))
        assertNull(resolve(temp.newFile("broken.gguf").apply { writeBytes(gguf().dropLast(1).toByteArray()) }))
        assertNull(resolve(temp.newFile("partial.gguf.part").apply { writeBytes(gguf()) }))

        source.writeBytes(gguf("qwen35"))
        val changed = requireNotNull(resolve(source))
        assertEquals(direct.id, changed.id)
        assertFalse(ModelStorage.modelsExist(context, direct))
        assertFalse(binding.canReuse(context, direct))
        assertFalse(binding.canReuse(context, changed))
        binding.clear()
        assertNull(binding.model)
        assertFalse(binding.canReuse(context, direct))
        assertTrue(source.isFile)
        assertTrue(ScannedModelRegistry.models() === before)
    }

    @Test
    fun cancelDuringCopyAndAfterFinalChunkLeavesNoVisibleOrStagedModel() {
        val root = temp.newFolder()
        val prior = copy(root, entry("prior.gguf"))
        val data = gguf() + ByteArray(2 * 1024 * 1024)
        val plan = LocalModelImport.Plan("large", listOf(entry("new.gguf", data)))
        for (stopAt in listOf(1L, plan.bytes)) {
            var received = 0L
            assertThrows(CancellationException::class.java) {
                LocalModelImport.copy(root, plan, {
                    if (received >= stopAt) throw CancellationException()
                }, { received = it }, { Long.MAX_VALUE })
            }
            assertEquals(listOf(prior), root.listFiles()!!.toList())
            assertTrue(File(prior, "prior.gguf").isFile)
        }
    }

    @Test
    fun lowSpaceIsRejectedBeforeOpeningTheSelectedDocument() {
        val root = temp.newFolder()
        val plan = LocalModelImport.Plan("model", listOf(LocalModelImport.Entry("x.gguf", 4096L) {
            error("No read before preflight")
        }))
        val failure = assertThrows(LocalModelImport.NoSpace::class.java) {
            LocalModelImport.copy(root, plan, {}, {}, { 0L })
        }
        assertEquals(4096L, failure.decision.remainingDownloadBytes)
        assertTrue(root.listFiles()!!.isEmpty())
    }

    @Test
    fun interruptedImportIsInvisibleAndOnlyOwnedStagingFoldersAreCleaned() {
        val root = temp.newFolder()
        val interrupted = listOf(".incoming-", ".removing-").map {
            File(root, it + UUID.randomUUID()).apply { mkdir(); File(this, "model.gguf").writeBytes(gguf()) }
        }
        val unrelated = File(root, ".incoming-photos").apply { mkdir() }
        assertTrue(ScannedModelRegistry.scanRoot(root).isEmpty())
        LocalModelImport.cleanInterrupted(root)
        assertTrue(interrupted.none { it.exists() })
        assertTrue(unrelated.isDirectory)
    }

    @Test
    fun copiesWithTheSameNameRemainIndependentAndUnownedFilesPreventRemoval() {
        val root = temp.newFolder()
        val first = copy(root, entry("same.gguf"))
        val second = copy(root, entry("same.gguf"))
        val models = ScannedModelRegistry.scanRoot(root)
        assertEquals(2, models.map { it.id }.distinct().size)
        File(first, "personal.txt").writeText("keep")
        val a = models.single { it.localRelativePath!!.startsWith(first.name) }
        assertFalse(LocalModelImport.removeCopy(root, a))
        assertTrue(LocalModelImport.removeCopy(root, models.single { it.id != a.id }))
        assertFalse(second.exists())
        assertEquals("keep", File(first, "personal.txt").readText())
    }

    @Test
    fun noEscapesAliasesDuplicateNamesOrDownloadPaths() {
        for (path in listOf("../x.gguf", "/x.gguf", "a/./x.gguf", "a\\x.gguf", "a//x.gguf",
            "downloads/a.gguf", "previous/x.gguf", "payload/x.gguf", ".incoming-data/a.gguf", "x.gguf.tmp")) {
            assertFalse(path, LocalModelImport.isSupportedPath(path))
        }
        assertThrows(IllegalArgumentException::class.java) {
            LocalModelImport.Plan("files", listOf(entry("a.gguf"), entry("A.gguf")))
        }
        val root = temp.newFolder()
        val external = temp.newFile("external.gguf").apply { writeBytes(gguf()) }
        Files.createSymbolicLink(File(root, "shortcut.gguf").toPath(), external.toPath())
        assertTrue(ScannedModelRegistry.scanRoot(root).isEmpty())
    }

    @Test
    fun rejectPartialOrInvalidDataAndMixedFoldersWithoutPublishingAnything() {
        val root = temp.newFolder()
        val tensor = gguf()
        for (invalid in listOf(
            byteArrayOf(1), tensor.copyOf(tensor.size - 1), gguf("clip"), gguf("dspark"),
            GgufBuilder().addString("general.architecture", "llama").build(),
            GgufBuilder().addString("general.architecture", "llama").addString("general.type", "adapter").build("w"),
        )) {
            assertThrows(IllegalArgumentException::class.java) { copy(root, entry("x.gguf", invalid)) }
        }
        for (delta in listOf(-1L, 1L)) {
            assertThrows(IOException::class.java) {
                copy(root, LocalModelImport.Entry("x.gguf", tensor.size + delta) { tensor.inputStream() })
            }
        }
        assertThrows(IllegalArgumentException::class.java) { copy(root, entry("a.gguf"), entry("b.gguf")) }
        assertTrue(root.listFiles()!!.isEmpty())
    }

    @Test
    fun splitImportRequiresCompleteMatchingSequenceAndOnlyRegistersTheFirstFile() {
        val root = temp.newFolder()
        val first = entry("demo-00001-of-00002.gguf",
            GgufBuilder().addString("general.architecture", "llama").addSplit(0, 2).build("a"))
        val last = entry("demo-00002-of-00002.gguf", GgufBuilder().addSplit(1, 2).build("b"))
        assertThrows(IllegalArgumentException::class.java) { copy(root, first) }
        assertThrows(IllegalArgumentException::class.java) {
            copy(root, first, entry(last.path, GgufBuilder().addSplit(0, 2).build("b")))
        }
        assertThrows(IllegalArgumentException::class.java) {
            copy(root, first, entry(last.path, GgufBuilder().addSplit(1, 2, 3).build("b")))
        }
        val directory = copy(root, first, last)
        val model = ScannedModelRegistry.scanRoot(root).single()
        assertEquals(first.path, model.ggufFileName)
        assertEquals(first.bytes + last.bytes, model.installedBytes)
        assertTrue(ModelStorage.localModelsExistInRoot(root, model))
        assertNull(ScannedModelRegistry.directModel(File(directory, first.path)))
        File(directory, last.path).delete()
        assertFalse(ModelStorage.localModelsExistInRoot(root, model))
        assertTrue(ScannedModelRegistry.scanRoot(root).isEmpty())
    }

    @Test
    fun projectorAndDraftAreNeverOfferedAsChatModelsOrAttachedToUnrelatedSiblings() {
        val root = temp.newFolder()
        File(root, "one.gguf").writeBytes(gguf())
        File(root, "two.gguf").writeBytes(gguf())
        File(root, "mmproj-one.gguf").writeBytes(gguf("clip"))
        File(root, "Llama-Vision-mmproj-f16.gguf").writeBytes(gguf("clip"))
        File(root, "image-encoder.gguf").writeBytes(gguf("clip"))
        File(root, "draft.gguf").writeBytes(gguf("dflash"))
        val models = ScannedModelRegistry.scanRoot(root)
        assertEquals(listOf("one.gguf", "two.gguf"), models.map { it.ggufFileName })
        assertTrue(models.all { ModelStorage.resolveEffectiveMmprojPath(root, it) == null })
        assertTrue(chatModelChoices(models, { false }, { false }).isEmpty())
        assertTrue(models.none { ModelAdapter.shouldCommitSelectionOnClick(it, ModelRowState.PAUSED) })
        assertTrue(models.all { ModelAdapter.shouldCommitSelectionOnClick(it, ModelRowState.READY) })
    }

    @Test
    fun validateQuantizedRowWidthsAndExactBlockSizesIncludingHexagonTypes() {
        val file = temp.newFile("quant.gguf")
        // Q4_0, Q8_0, Q2_K, Q4_K, IQ2_NL, IQ3_NL_G16 and TQ4_0.
        for ((type, width, size) in listOf(
            Triple(2u, 32L, 18), Triple(8u, 32L, 34), Triple(10u, 256L, 84),
            Triple(12u, 256L, 144), Triple(43u, 32L, 10), Triple(46u, 16L, 7),
            Triple(48u, 128L, 66),
        )) {
            val builder = GgufBuilder().addString("general.architecture", "llama")
            file.writeBytes(builder.build("w", longArrayOf(width), type, size))
            assertTrue("type=$type exact block", GgufMetadataReader.hasTensorData(file))
            file.writeBytes(builder.build("w", longArrayOf(width), type, size - 1))
            assertFalse("type=$type truncated block", GgufMetadataReader.hasTensorData(file))
            file.writeBytes(builder.build("w", longArrayOf(1, width), type, size))
            assertFalse("type=$type wrong row width", GgufMetadataReader.hasTensorData(file))
        }
    }

    @Test
    fun missingQuantizedPayloadAndWrongOffsetsCannotBePublished() {
        val root = temp.newFolder()
        val builder = GgufBuilder().addString("general.architecture", "llama")
        for (bad in listOf(
            builder.build("w", longArrayOf(32), 2u, 4),
            builder.build("w", longArrayOf(32), 2u, 50, 32),
            builder.build("w", longArrayOf(Long.MAX_VALUE, 2)),
            builder.build("w", longArrayOf(32), 5u, 64),
        )) {
            assertThrows(IllegalArgumentException::class.java) { copy(root, entry("x.gguf", bad)) }
            assertTrue(root.listFiles()!!.isEmpty())
        }
    }

    @Test
    fun metadataOnlyFirstShardRequiresItsCompleteTensorBearingSibling() {
        val root = temp.newFolder()
        val first = entry("model-00001-of-00002.gguf",
            GgufBuilder().addString("general.architecture", "llama").addSplit(0, 2, 1).build())
        val last = entry("model-00002-of-00002.gguf", GgufBuilder().addSplit(1, 2, 1).build("b"))
        assertThrows(IllegalArgumentException::class.java) { copy(root, first) }
        copy(root, first, last)
        assertEquals(first.path, ScannedModelRegistry.scanRoot(root).single().ggufFileName)
    }

    @Test
    fun splitProjectorCannotBeMistakenForAStandaloneCompanion() {
        val root = temp.newFolder()
        val clip = GgufBuilder().addString("general.architecture", "clip")
        assertThrows(IllegalArgumentException::class.java) {
            copy(root, entry("one.gguf"), entry("mmproj-00001-of-00002.gguf", clip.addSplit(0, 2).build("w")))
        }
        assertTrue(root.listFiles()!!.isEmpty())
        copy(root, entry("one.gguf"), entry("mmproj-one.gguf", gguf("clip")))
        assertEquals("mmproj-one.gguf", ScannedModelRegistry.scanRoot(root).single().mmprojFileName)
    }
}
