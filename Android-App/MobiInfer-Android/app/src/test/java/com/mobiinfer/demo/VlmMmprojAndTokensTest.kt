package com.mobiinfer.demo

import com.mobiinfer.demo.model.ExternalMoEPackage
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assume
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import java.nio.file.Files
import java.security.MessageDigest

class VlmMmprojAndTokensTest {

    @get:Rule
    val tempFolder = TemporaryFolder()

    @Test
    fun qwen4CatalogEntriesConfigureOptionalMmprojAndDynamicVisionTokenRange() {
        val qwen4Ids = listOf(
            "qwen4-35b-a3b-iq2-nl-g16",
            "qwen4-35b-a3b-mix23",
            "qwen4-35b-a3b-iq3-nl-g16",
            "qwen4-35b-a3b-iq4-nl",
            "qwen4-35b-a3b-iq5-nl-g16",
        )
        for (id in qwen4Ids) {
            val info = ModelInfo.AVAILABLE_MODELS.first { it.id == id }
            assertEquals("$id imageMinTokens", 64, info.imageMinTokens)
            assertEquals("$id imageMaxTokens", 1024, info.imageMaxTokens)
            assertEquals("$id defaultImageScaleFactor", 1.0f, info.defaultImageScaleFactor, 1e-6f)
            assertEquals(
                "$id catalog mmprojFileName",
                "models/mmproj-Qwen4-35B-A3B-Q8_0-pad4320.gguf",
                info.mmprojFileName,
            )
            assertEquals(
                "$id catalog mmprojSha256",
                "9fefdcf7665ecb98cb390596b375f3f4ecd32a2da25eabaa3aad08a261ecc50e",
                info.mmprojSha256,
            )
            assertTrue("$id mmproj must be optional for existing text-only installs", info.mmprojOptionalForInference)
            assertFalse("$id is no longer marked purely text-only", info.isTextOnly)
        }
    }

    @Test
    fun qwen4OptionalMmprojAllowsTextOnlyLoadAndGatesVisionSupportByDiskPresence() {
        val root = tempFolder.newFolder("qwen4-optional-mmproj")
        val modelsDir = File(root, "models").apply { mkdirs() }
        val expertsDir = File(root, "experts-htp-tiled").apply { mkdirs() }
        val qwen4 = requireNotNull(ModelInfo.findModelFor("qwen4-35b-a3b-iq2-nl-g16", RuntimeBackend.NPU_HEXAGON))

        // Populate a pre-upgrade Qwen4 install (GGUF + draft + 40 experts, NO mmproj).
        File(modelsDir, "qwen4-les-hexagon.gguf").writeBytes(byteArrayOf(1, 2, 3))
        File(modelsDir, "Qwen4-35B-A3B-DFlashSpine-IQ2.gguf").writeBytes(byteArrayOf(4, 5, 6))
        File(expertsDir, "manifest.json").writeText("{}")
        for (i in 0 until qwen4.expertsLayerCount) {
            File(expertsDir, "layer_%03d.bin".format(i)).writeBytes(byteArrayOf(7))
        }

        // Existing install stays runnable in text-only mode and reports an optional mmproj update.
        assertTrue(ModelStorage.modelsExistInDir(root, qwen4))
        assertNull(qwen4.missingRequiredMmprojFile(root))
        assertFalse(ModelStorage.hasVisionSupport(root, qwen4))
        assertNull(ModelStorage.resolveEffectiveMmprojPath(root, qwen4))
        assertTrue(ModelStorage.hasMmprojUpdateInDir(root, qwen4))

        // Installing the catalog mmproj immediately enables vision support.
        val mmprojBytes = byteArrayOf(10, 20, 30, 40)
        val mmprojFile = File(root, requireNotNull(qwen4.mmprojFileName)).apply {
            writeBytes(mmprojBytes)
        }
        assertTrue(ModelStorage.hasVisionSupport(root, qwen4))
        assertEquals(mmprojFile.absolutePath, ModelStorage.resolveEffectiveMmprojPath(root, qwen4))
        // Mismatched SHA-256 still flags update available.
        assertTrue(ModelStorage.hasMmprojUpdateInDir(root, qwen4))

        // Matching SHA-256 clears the update flag cleanly.
        val actualSha = MessageDigest.getInstance("SHA-256")
            .digest(mmprojBytes)
            .joinToString("") { "%02x".format(it) }
        val weights = qwen4.weights as ExternalMoEPackage
        val pinned = weights.copy(projector = requireNotNull(weights.projector).copy(sha256 = actualSha))
        val pinnedModel = qwen4.copy(variant = qwen4.variant.copy(packages = listOf(pinned)))
        assertFalse(ModelStorage.hasMmprojUpdateInDir(root, pinnedModel))
    }

    @Test
    fun nonOptionalMultimodalModelStillRequiresMmprojForModelsExist() {
        val root = tempFolder.newFolder("qwen3-vl-required-mmproj")
        val vlm = requireNotNull(ModelInfo.findModelFor("qwen3-vl-4b-instruct", RuntimeBackend.NPU_HEXAGON))
        assertFalse(vlm.mmprojOptionalForInference)
        File(root, vlm.ggufFileName).writeBytes(byteArrayOf(1, 2, 3))

        assertFalse("Required mmproj missing must keep modelsExist false", ModelStorage.modelsExistInDir(root, vlm))
        assertNotNull(vlm.missingRequiredMmprojFile(root))
        assertTrue("Catalog multimodal model keeps vision capability flag", ModelStorage.hasVisionSupport(root, vlm))

        File(root, requireNotNull(vlm.mmprojFileName)).writeBytes(byteArrayOf(4, 5, 6))
        assertTrue(ModelStorage.modelsExistInDir(root, vlm))
        assertNull(vlm.missingRequiredMmprojFile(root))
    }

    @Test
    fun findSideloadedMmprojDetectsModelsSubdirAndPrefersPad4320() {
        val root = tempFolder.newFolder("qwen4")
        val modelsDir = File(root, "models").apply { mkdirs() }
        // Main GGUF and draft must never be mistaken for an mmproj.
        File(modelsDir, "qwen4-les-hexagon.gguf").writeBytes(byteArrayOf(1, 2, 3))
        File(modelsDir, "Qwen4-35B-A3B-Dflash2-Q4_0.gguf").writeBytes(byteArrayOf(1, 2, 3))

        assertNull(ModelStorage.findSideloadedMmproj(root, "models/qwen4-les-hexagon.gguf"))

        val unpadded = File(modelsDir, "mmproj-Qwen4-35B-A3B-Q8_0.gguf").apply {
            writeBytes(byteArrayOf(1, 2, 3, 4))
        }
        assertEquals(
            unpadded.canonicalPath,
            ModelStorage.findSideloadedMmproj(root, "models/qwen4-les-hexagon.gguf")?.canonicalPath
        )

        val padded = File(root, "mmproj-Qwen4-35B-A3B-Q8_0-pad4320.gguf").apply {
            writeBytes(byteArrayOf(1, 2, 3, 4, 5))
        }
        assertEquals(
            "pad4320 HTP projector must be preferred over unpadded mmproj",
            padded.canonicalPath,
            ModelStorage.findSideloadedMmproj(root, "models/qwen4-les-hexagon.gguf")?.canonicalPath
        )
    }

    @Test
    fun findSideloadedMmprojIgnoresPartialAndEmptyFiles() {
        val root = tempFolder.newFolder("qwen4-partial")
        val modelsDir = File(root, "models").apply { mkdirs() }

        // 0-byte placeholder file must be ignored.
        File(modelsDir, "mmproj-empty.gguf").createNewFile()

        // In-progress download with companion .part must be ignored.
        val partial = File(modelsDir, "mmproj-Qwen4-35B-A3B-Q8_0-pad4320.gguf").apply {
            writeBytes(byteArrayOf(1, 2, 3))
        }
        File(partial.path + ".part").writeBytes(byteArrayOf(9))

        assertNull(ModelStorage.findSideloadedMmproj(root, "models/qwen4-les-hexagon.gguf"))

        // Once the .part marker is removed, detection succeeds immediately.
        File(partial.path + ".part").delete()
        assertEquals(
            partial.canonicalPath,
            ModelStorage.findSideloadedMmproj(root, "models/qwen4-les-hexagon.gguf")?.canonicalPath
        )
    }

    @Test
    fun findSideloadedMmprojRejectsSymlinksEscapingModelRoot() {
        val root = tempFolder.newFolder("qwen4-sym")
        val modelsDir = File(root, "models").apply { mkdirs() }
        val outsideDir = tempFolder.newFolder("outside")
        // Sibling directory sharing the same path prefix as `root` must also be rejected.
        val siblingPrefixDir = File(root.parentFile, "qwen4-sym-evil").apply { mkdirs() }

        val outsideTarget = File(outsideDir, "mmproj-outside-pad4320.gguf").apply {
            writeBytes(byteArrayOf(1, 2, 3, 4))
        }
        val siblingTarget = File(siblingPrefixDir, "mmproj-sibling-pad4320.gguf").apply {
            writeBytes(byteArrayOf(5, 6, 7, 8))
        }

        val linkOutside = File(modelsDir, "mmproj-link-pad4320.gguf").toPath()
        val linkSibling = File(root, "mmproj-sibling-pad4320.gguf").toPath()
        try {
            Files.createSymbolicLink(linkOutside, outsideTarget.toPath())
            Files.createSymbolicLink(linkSibling, siblingTarget.toPath())
        } catch (_: UnsupportedOperationException) {
            Assume.assumeTrue("Filesystem does not support symlinks", false)
        } catch (_: SecurityException) {
            Assume.assumeTrue("Symlink creation denied by test environment", false)
        }

        assertNull(
            "Escaping symlinks outside modelRootDir must be ignored",
            ModelStorage.findSideloadedMmproj(root, "models/qwen4-les-hexagon.gguf")
        )

        // A valid in-root mmproj must still be chosen even when escaping pad4320 symlinks exist.
        val validInRoot = File(modelsDir, "mmproj-Qwen4-35B-A3B-Q8_0.gguf").apply {
            writeBytes(byteArrayOf(9, 10, 11))
        }
        assertEquals(
            validInRoot.canonicalPath,
            ModelStorage.findSideloadedMmproj(root, "models/qwen4-les-hexagon.gguf")?.canonicalPath
        )
    }

    @Test
    fun findSideloadedMmprojRejectsTraversalAndEscapingModelsDirSymlinkWhileAllowingInternalSymlink() {
        val outsideDir = tempFolder.newFolder("outside-dir")
        File(outsideDir, "mmproj-outside-pad4320.gguf").writeBytes(byteArrayOf(1, 2, 3))

        // 1. Directory traversal via ggufRelativePath must not escape modelRootDir.
        val rootTraversal = tempFolder.newFolder("qwen4-traversal")
        assertNull(
            ModelStorage.findSideloadedMmproj(rootTraversal, "../outside-dir/model.gguf")
        )

        // 2. `models` subdirectory symlinked outside modelRootDir must be ignored.
        val rootBadModels = tempFolder.newFolder("qwen4-bad-models")
        try {
            Files.createSymbolicLink(File(rootBadModels, "models").toPath(), outsideDir.toPath())
        } catch (_: UnsupportedOperationException) {
            Assume.assumeTrue("Filesystem does not support symlinks", false)
        } catch (_: SecurityException) {
            Assume.assumeTrue("Symlink creation denied by test environment", false)
        }
        assertNull(
            ModelStorage.findSideloadedMmproj(rootBadModels, "models/qwen4-les-hexagon.gguf")
        )

        // 3. Symlink staying strictly inside modelRootDir remains valid.
        val rootInternal = tempFolder.newFolder("qwen4-internal-sym")
        val internalModels = File(rootInternal, "models").apply { mkdirs() }
        val realProjector = File(internalModels, "mmproj-real.gguf").apply {
            writeBytes(byteArrayOf(1, 2, 3, 4))
        }
        val internalLink = File(rootInternal, "mmproj-alias-pad4320.gguf").toPath()
        Files.createSymbolicLink(internalLink, realProjector.toPath())
        assertEquals(
            realProjector.canonicalPath,
            ModelStorage.findSideloadedMmproj(rootInternal, "models/qwen4-les-hexagon.gguf")?.canonicalPath
        )
    }
}
