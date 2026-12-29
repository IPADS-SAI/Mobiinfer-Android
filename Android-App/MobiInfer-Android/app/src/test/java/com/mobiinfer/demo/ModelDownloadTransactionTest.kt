package com.mobiinfer.demo

import java.io.File
import java.io.IOException
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import java.nio.file.attribute.BasicFileAttributes
import java.util.concurrent.CancellationException
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

class ModelDownloadTransactionTest {
    @get:Rule
    val temp = TemporaryFolder()

    private fun transaction(
        installed: File,
        root: File,
        retain: (File, File, () -> Unit) -> Unit = { source, target, _ -> Files.createLink(target.toPath(), source.toPath()) },
        move: (File, File) -> Unit = { source, target ->
            Files.move(source.toPath(), target.toPath(), StandardCopyOption.REPLACE_EXISTING)
        },
    ) = ModelDownloadTransaction(
        installed = installed,
        root = root,
        move = move,
        retain = retain,
        fileIdentity = { file ->
            if (file.exists()) Files.readAttributes(file.toPath(), BasicFileAttributes::class.java).fileKey().toString() else null
        },
    )

    private fun write(root: File, relative: String, text: String): File =
        File(root, relative).apply {
            parentFile!!.mkdirs()
            writeText(text)
        }

    @Test
    fun preparingUpdateReusesCachedDigestForStagedWeights() {
        val installed = temp.newFolder("cached-install")
        val weights = write(installed, "models/weights.gguf", "unchanged weights")
        val expectedDigest = requireNotNull(ModelStorage.cachedSha256(weights))
        val download = transaction(installed, temp.newFolder("cached-stage"))
        download.prepare()

        val stagedWeights = File(download.payload, "models/weights.gguf")
        assertEquals(expectedDigest, ModelStorage.cachedSha256(stagedWeights) {
            error("Staged weights were rehashed")
        })
    }

    @Test
    fun bundleTransferDenominatorExcludesVerifiedLocalWeights() {
        val total = 24_277_479_397L
        val reused = 23_930_105_669L
        val draft = 347_373_728L
        assertEquals(draft, ModelDownloader.remainingBundleDownloadBytes(total, reused, 1, null))
        assertEquals(draft, ModelDownloader.remainingBundleDownloadBytes(total - 1, reused, 1, draft))
        assertEquals(total, ModelDownloader.remainingBundleDownloadBytes(total, 0, 45, null))
        assertEquals(0L, ModelDownloader.remainingBundleDownloadBytes(total, total, 0, null))
    }

    @Test
    fun preparingFreshDownloadDoesNotLinkLegacyReadmeAndLockFiles() {
        val models = temp.newFolder("metadata-only-install")
        val old = File(models, "mix23")
        val readme = write(old, "README.md", "a".repeat(5250))
        write(old, ".download.lock", "")
        val download = transaction(old, File(models, "stage"))

        download.prepare()

        assertTrue(download.payload.isDirectory)
        assertTrue(download.payload.listFiles().orEmpty().isEmpty())
        assertEquals(5250L, readme.length())
    }

    @Test
    fun discardUpdatePreservesOldModelAndOtherTransactions() {
        val models = temp.newFolder("models")
        val old = File(models, "first")
        val firstRoot = File(models, ".first-download")
        val secondRoot = File(models, ".second-download")
        write(old, "models/model.gguf", "old weights")
        write(old, "experts/layer_000.bin", "old layer")
        write(old, "experts/manifest.json", "old manifest")
        val first = transaction(old, firstRoot)
        val second = transaction(File(models, "second"), secondRoot)
        first.prepare()
        second.prepare()
        val replacement = write(first.payload, "experts/layer_000.bin.tmp", "new layer")
        Files.move(
            replacement.toPath(),
            File(first.payload, "experts/layer_000.bin").toPath(),
            StandardCopyOption.REPLACE_EXISTING,
        )
        write(first.payload, "experts/layer_001.bin.tmp", "partial")
        write(second.payload, "model.gguf.tmp", "other in progress")

        first.discard()

        assertEquals("old weights", File(old, "models/model.gguf").readText())
        assertEquals("old layer", File(old, "experts/layer_000.bin").readText())
        assertEquals("old manifest", File(old, "experts/manifest.json").readText())
        assertFalse(firstRoot.exists())
        assertEquals("other in progress", File(second.payload, "model.gguf.tmp").readText())
    }

    @Test
    fun repeatedPrepareRetainsPartialStagingAndCountsOnlyNewBytes() {
        val models = temp.newFolder("resume")
        val old = File(models, "first")
        val root = File(models, ".first-download")
        val shared = File(models, "shared")
        write(old, "weights.gguf", "old content")
        val first = transaction(old, root)
        first.prepare()
        write(first.payload, "experts/layer.bin.tmp", "partial")
        write(first.shared, "accessory.tmp", "shared partial")

        val afterRestart = transaction(old, root)
        afterRestart.prepare()
        assertEquals("old content", File(old, "weights.gguf").readText())
        assertEquals("partial", File(afterRestart.payload, "experts/layer.bin.tmp").readText())
        assertEquals("shared partial", File(afterRestart.shared, "accessory.tmp").readText())
        assertEquals("partial".length + "shared partial".length.toLong(), afterRestart.stagedBytes(shared))
    }

    @Test
    fun resumableStagingCountsNewPayloadAndKeepsSharedFileAccounting() {
        val models = temp.newFolder("metadata-only")
        val installed = File(models, "model")
        val staged = File(models, ".model-download")
        val shared = File(models, "shared")
        write(installed, "model.gguf", "installed weight")
        val download = transaction(installed, staged)
        download.prepare()

        fun resumableBytes() = download.stagedBytes(shared, ModelStorage::isResumableModelPayload)

        assertEquals(0L, resumableBytes())
        write(download.payload, "README.md", "download notes")
        write(download.payload, "experts-htp-tiled/manifest.json", "{}")
        write(download.payload, "models/draft.gguf.tmp", "")
        assertTrue(download.stagedBytes(shared) > 0L)
        assertEquals(0L, resumableBytes())

        val shard = write(download.payload, "experts-htp-tiled/layer_000.bin", "verified shard")
        val partial = write(download.payload, "models/draft.gguf.tmp", "partial draft")
        val sharedPayload = write(download.shared, "tokenizer.json", "shared tokenizer")
        assertEquals(shard.length() + partial.length() + sharedPayload.length(), resumableBytes())
    }

    @Test
    fun discardFreshPartialDownloadRemovesNewFilesWithoutTouchingOtherModel() {
        val models = temp.newFolder("fresh")
        val target = File(models, "first")
        val root = File(models, ".first-download")
        val other = write(models, "second/weights.gguf", "other weights")
        val first = transaction(target, root)
        first.prepare()
        write(first.payload, "expert/layer_000.bin", "verified new shard")
        write(first.payload, "expert/layer_001.bin.tmp", "partial new shard")

        first.discard()

        assertFalse(root.exists())
        assertFalse(target.exists())
        assertEquals("other weights", other.readText())
    }

    @Test
    fun legacyPartialFileCanBeResumedOrDiscardedWithoutRemovingOldWeights() {
        val models = temp.newFolder("legacy")
        val old = File(models, "first")
        val root = File(models, ".first-download")
        write(old, "weights.gguf", "old")
        write(old, "experts/layer.bin.tmp", "legacy partial")
        val first = transaction(old, root)

        first.prepare()
        assertEquals("legacy partial", File(first.payload, "experts/layer.bin.tmp").readText())
        assertFalse(File(old, "experts/layer.bin.tmp").exists())
        first.discard()

        assertEquals("old", File(old, "weights.gguf").readText())
        assertFalse(root.exists())
    }

    @Test
    fun failedPromotionRestoresOldPackageAndRetainsStagedFiles() {
        val models = temp.newFolder("failed")
        val old = File(models, "first")
        val root = File(models, ".first-download")
        write(old, "weights.gguf", "old")
        val first = transaction(old, root) { source, target ->
            if (source == File(root, "payload")) throw IOException("promotion failure")
            Files.move(source.toPath(), target.toPath())
        }
        first.prepare()
        write(first.payload, "new.bin", "new")

        try {
            first.install()
            throw AssertionError("Expected promotion to fail")
        } catch (expected: IOException) {
            assertEquals("promotion failure", expected.message)
        }

        assertEquals("old", File(old, "weights.gguf").readText())
        assertEquals("new", File(first.payload, "new.bin").readText())
        assertFalse(File(root, "previous").exists())
    }

    @Test
    fun recoverAfterInterruptedRenameRestoresOriginalAndCanResume() {
        val models = temp.newFolder("recovery")
        val old = File(models, "first")
        val root = File(models, ".first-download")
        write(old, "weights.gguf", "old")
        val first = transaction(old, root)
        first.prepare()
        write(first.payload, "new.bin", "new")
        Files.move(old.toPath(), File(root, "previous").toPath())

        val afterRestart = transaction(old, root)
        assertEquals("old", File(afterRestart.visibleInstall, "weights.gguf").readText())
        afterRestart.restoreMissingInstall()
        assertEquals("old", File(old, "weights.gguf").readText())
        assertEquals("new", File(afterRestart.payload, "new.bin").readText())
        afterRestart.recover()
        assertEquals("old", File(old, "weights.gguf").readText())
        assertEquals("new", File(afterRestart.payload, "new.bin").readText())
        assertFalse(File(root, "previous").exists())
    }

    @Test
    fun successfulInstallPublishesNewPackageAndCleansBackup() {
        val models = temp.newFolder("commit")
        val old = File(models, "first")
        val root = File(models, ".first-download")
        write(old, "weights.gguf", "old")
        val first = transaction(old, root)
        first.prepare()
        val replacement = write(first.payload, "weights.gguf.tmp", "new")
        Files.move(
            replacement.toPath(),
            File(first.payload, "weights.gguf").toPath(),
            StandardCopyOption.REPLACE_EXISTING,
        )
        first.install()
        assertEquals("new", File(old, "weights.gguf").readText())
        assertEquals("old", File(root, "previous/weights.gguf").readText())
        first.finish()
        assertTrue(File(old, "weights.gguf").isFile)
        assertFalse(root.exists())
    }

    @Test
    fun publishesAlreadyDownloadedAccessoryWithRenameAndRollsBackToStaging() {
        val models = temp.newFolder("rename-share")
        val root = File(models, "download")
        val download = transaction(File(models, "model"), root)
        download.prepare()
        val stage = write(download.shared, "encoder.gguf", "complete encoder")
        val stageKey = Files.readAttributes(stage.toPath(), BasicFileAttributes::class.java).fileKey()
        val target = write(models, "shared/encoder.gguf", "old incomplete encoder")

        download.publishSharedFile("encoder.gguf", target)

        assertFalse(stage.exists())
        assertEquals(stageKey, Files.readAttributes(target.toPath(), BasicFileAttributes::class.java).fileKey())
        val restarted = transaction(download.installed, root)
        assertTrue(restarted.hasSharedPublication)
        restarted.rollbackSharedFile("encoder.gguf", target, keepPublished = false)
        restarted.rollbackSharedFile("encoder.gguf", target, keepPublished = false)
        assertEquals("complete encoder", stage.readText())
        assertEquals("old incomplete encoder", target.readText())
    }

    @Test
    fun restoresPreviousAccessoryAfterInterruptionBetweenRenames() {
        val models = temp.newFolder("interrupted-publish")
        val root = File(models, "download")
        val download = transaction(File(models, "model"), root) { source, target ->
            if (source.parentFile == File(root, "shared")) throw IOException("interrupted")
            Files.move(source.toPath(), target.toPath())
        }
        val stage = write(download.shared, "encoder.gguf", "verified encoder")
        val target = write(models, "shared/encoder.gguf", "incomplete encoder")
        val error = runCatching { download.publishSharedFile("encoder.gguf", target) }.exceptionOrNull()
        assertEquals("interrupted", error?.message)
        assertFalse(target.exists())

        val restarted = transaction(download.installed, root)
        restarted.rollbackSharedFile("encoder.gguf", target, keepPublished = false)

        assertEquals("verified encoder", stage.readText())
        assertEquals("incomplete encoder", target.readText())
    }

    @Test
    fun rollbackRetainsSharedAccessoryClaimedByAnotherModel() {
        val models = temp.newFolder("shared-claimed")
        val root = File(models, "download")
        val download = transaction(File(models, "model"), root)
        val stage = write(download.shared, "encoder.gguf", "verified encoder")
        val target = write(models, "shared/encoder.gguf", "incomplete encoder")
        download.publishSharedFile("encoder.gguf", target)

        transaction(download.installed, root).rollbackSharedFile("encoder.gguf", target, keepPublished = true)

        assertEquals("verified encoder", target.readText())
        assertFalse(stage.exists())
    }

    @Test
    fun rollbackRecoversSharedJournalFromOlderHardLinkRelease() {
        val models = temp.newFolder("legacy-publication")
        val root = File(models, "download")
        val download = transaction(File(models, "model"), root)
        val stage = write(download.shared, "encoder.gguf", "verified encoder")
        val target = File(models, "shared/encoder.gguf").apply { parentFile!!.mkdirs() }
        val marker = File(root, "published-shared/encoder.gguf").apply { parentFile!!.mkdirs() }
        Files.createLink(target.toPath(), stage.toPath())
        Files.createLink(marker.toPath(), stage.toPath())
        write(root, "previous-shared/encoder.gguf", "incomplete encoder")

        download.rollbackSharedFile("encoder.gguf", target, keepPublished = false)

        assertEquals("verified encoder", stage.readText())
        assertEquals("incomplete encoder", target.readText())
        assertFalse(marker.exists())
    }

    @Test
    fun interruptedCopyFallbackLeavesInstalledFileAndCanBeRetried() {
        val models = temp.newFolder("copy-retain")
        val original = write(models, "model/weights.gguf", "installed weight")
        val root = File(models, "download")
        val download = transaction(original.parentFile!!, root, retain = { source, target, checkCancelled ->
            ModelDownloadTransaction.copyForDownload(source, target, { from, to -> Files.move(from.toPath(), to.toPath()) }, checkCancelled)
        })
        var checks = 0
        val error = runCatching {
            download.prepare { if (++checks == 3) throw CancellationException("stop") }
        }.exceptionOrNull()
        assertTrue(error is CancellationException)
        assertTrue(download.payload.listFiles().orEmpty().isEmpty())
        assertEquals("installed weight", original.readText())

        download.prepare()
        val copy = File(download.payload, original.name)
        assertEquals(original.readText(), copy.readText())
        assertFalse(Files.isSameFile(original.toPath(), copy.toPath()))
        download.discard()
        assertEquals("installed weight", original.readText())
    }

    @Test
    fun copyOnlyPauseReservesSpaceForRemainingCopiesAndNewDraft() {
        val models = temp.newFolder("fallback")
        val installed = File(models, "installed")
        val root = File(models, "stage")
        val shared = File(models, "shared")
        val shard = write(installed, "experts/layer.bin", "a".repeat(2048))
        val draft = write(installed, "models/draft.gguf", "b".repeat(1024))
        var copies = 0
        fun download() = transaction(installed, root, retain = { source, target, check ->
            if (++copies == 2) throw CancellationException("pause")
            ModelDownloadTransaction.copyForDownload(
                source, target, { from, to -> Files.move(from.toPath(), to.toPath()) }, check,
            )
        })
        fun remaining(transaction: ModelDownloadTransaction) = StoragePreflight.remainingModelDownloadBytes(
            totalToFetch = 1024L,
            stagedBytes = transaction.stagedBytes(shared),
            legacyPartialBytes = 0L,
            hasInstalledModel = true,
            pendingCopyBytes = transaction.pendingCopyBytes(),
        )

        val first = download()
        assertEquals(4096L, remaining(first))
        assertFalse(StoragePreflight.decideDownloadSpace(remaining(first), 2048L, 0L).hasEnoughSpace)
        assertTrue(runCatching { first.prepare() }.exceptionOrNull() is CancellationException)
        val resumed = download()
        val copied = resumed.retainedCopyBytes()
        assertTrue(copied > 0L)
        assertEquals(0L, resumed.stagedBytes(shared))
        assertEquals(4096L - copied, remaining(resumed))
        resumed.prepare()
        resumed.prepare()
        assertEquals(3, copies)
        assertEquals(3072L, resumed.retainedCopyBytes())
        assertEquals(1024L, remaining(resumed))

        val partial = write(resumed.payload, "models/draft.gguf.tmp", "n".repeat(256))
        assertEquals(768L, remaining(download()))
        assertFalse(StoragePreflight.decideDownloadSpace(remaining(resumed), 0L).hasEnoughSpace)
        partial.appendText("n".repeat(768))
        Files.move(partial.toPath(), File(resumed.payload, "models/draft.gguf").toPath(), StandardCopyOption.REPLACE_EXISTING)
        assertEquals(0L, remaining(download()))
        assertEquals(2048L, resumed.retainedCopyBytes())
        resumed.discard()
        assertEquals("b".repeat(1024), draft.readText())
        assertEquals("a".repeat(2048), shard.readText())
        assertFalse(root.exists())
    }

    @Test
    fun resumeRefreshesUnmodifiedClonesOfReplacedLocalFilesAndDropsDeletedFiles() {
        val models = temp.newFolder("local-files")
        val installed = File(models, "installed")
        val root = File(models, "download")
        val local = write(installed, "models/local.gguf", "old")
        val obsolete = write(installed, "models/obsolete.gguf", "removed")
        val first = transaction(installed, root)
        first.prepare()
        assertEquals(0L, first.retainedCopyBytes())
        Files.move(write(models, "new.gguf", "new").toPath(), local.toPath(), StandardCopyOption.REPLACE_EXISTING)
        assertTrue(obsolete.delete())
        val extra = write(installed, "models/extra.gguf", "added")

        val resumed = transaction(installed, root)
        resumed.prepare()
        resumed.install()
        resumed.finish()
        assertEquals("new", local.readText())
        assertEquals("added", extra.readText())
        assertFalse(obsolete.exists())
    }

    @Test
    fun localChangeDuringDownloadBlocksSwapAndPreservesBothVersions() {
        val models = temp.newFolder("local-conflict")
        val installed = File(models, "installed")
        val root = File(models, "download")
        val local = write(installed, "model.gguf", "old")
        val first = transaction(installed, root)
        first.prepare()
        val replacement = write(first.payload, "model.gguf.tmp", "downloaded")
        val staged = File(first.payload, "model.gguf")
        Files.move(replacement.toPath(), staged.toPath(), StandardCopyOption.REPLACE_EXISTING)
        Files.move(write(models, "new.gguf", "personal").toPath(), local.toPath(), StandardCopyOption.REPLACE_EXISTING)

        assertTrue(runCatching { first.install() }.exceptionOrNull() is IOException)
        assertTrue(runCatching { transaction(installed, root).prepare() }.exceptionOrNull() is IOException)
        assertEquals("downloaded", staged.readText())
        assertEquals("personal", local.readText())
        first.discard()
        assertEquals("personal", local.readText())
    }

    @Test
    fun firstDownloadRejectsLocalFileCreatedWhilePausedAtTheStagedPath() {
        for (suffix in listOf("", ".tmp", ".part")) {
            val models = temp.newFolder()
            val installed = File(models, "installed")
            val root = File(models, "download")
            val first = transaction(installed, root)
            first.prepare()
            val staged = write(first.payload, "models/extra.gguf$suffix", "downloaded")
            val local = write(installed, "models/extra.gguf", "personal")

            val resumed = transaction(installed, root)
            assertTrue(runCatching { resumed.prepare() }.exceptionOrNull() is IOException)
            assertEquals("personal", local.readText())
            assertEquals("downloaded", staged.readText())
            resumed.discard()
            assertEquals("personal", local.readText())
        }
    }

    @Test
    fun partialUpdateRejectsAReplacementOfItsOriginalWhilePaused() {
        val models = temp.newFolder("paused-conflict")
        val installed = File(models, "installed")
        val root = File(models, "download")
        val local = write(installed, "draft.gguf", "previous")
        val first = transaction(installed, root)
        first.prepare()
        val staged = write(first.payload, "draft.gguf.tmp", "partial")
        Files.move(write(models, "new.gguf", "personal").toPath(), local.toPath(), StandardCopyOption.REPLACE_EXISTING)

        val resumed = transaction(installed, root)
        assertTrue(runCatching { resumed.prepare() }.exceptionOrNull() is IOException)
        assertEquals("personal", local.readText())
        assertEquals("partial", staged.readText())
        resumed.discard()
        assertEquals("personal", local.readText())
    }

    @Test
    fun resumedUpdatePublishesVerifiedReplacementWhenOriginalIsUnchanged() {
        val models = temp.newFolder("paused-update")
        val installed = File(models, "installed")
        val root = File(models, "download")
        val original = write(installed, "draft.gguf", "previous")
        val sibling = write(installed, "local.gguf", "untouched")
        val first = transaction(installed, root)
        first.prepare()
        val target = File(first.payload, "draft.gguf")
        Files.move(write(first.payload, "draft.gguf.tmp", "verified").toPath(), target.toPath(), StandardCopyOption.REPLACE_EXISTING)

        val resumed = transaction(installed, root)
        resumed.prepare()
        assertEquals("previous", original.readText())
        resumed.install()
        resumed.finish()
        assertEquals("verified", original.readText())
        assertEquals("untouched", sibling.readText())
    }

    @Test
    fun localSidecarsSurviveWhenNoInstalledWeightsArePresent() {
        val models = temp.newFolder("sidecars")
        val installed = File(models, "installed")
        val root = File(models, "download")
        val personal = write(installed, "private/personal.json", "custom")
        val adapter = write(installed, "user.lora", "adapter")
        val download = transaction(installed, root)
        assertEquals(personal.length() + adapter.length(), download.pendingCopyBytes())
        download.prepare()
        write(download.payload, "weights.gguf", "new")
        download.install()
        download.finish()
        assertEquals("custom", personal.readText())
        assertEquals("adapter", adapter.readText())
    }

    @Test
    fun linkedLocalDirectoryStopsAnUpdateBeforeThePackageCanBeRemoved() {
        val models = temp.newFolder("linked-sidecar")
        val installed = File(models, "installed").apply { mkdirs() }
        val personal = write(models, "external/personal.json", "custom")
        Files.createSymbolicLink(File(installed, "local").toPath(), personal.parentFile!!.toPath())
        val download = transaction(installed, File(models, "download"))

        assertTrue(runCatching { download.prepare() }.exceptionOrNull() is IOException)
        assertEquals("custom", personal.readText())
        assertTrue(Files.isSymbolicLink(File(installed, "local").toPath()))
    }
}
