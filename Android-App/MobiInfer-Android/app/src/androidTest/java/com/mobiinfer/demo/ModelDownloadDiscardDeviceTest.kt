package com.mobiinfer.demo

import android.os.SystemClock
import androidx.test.core.app.ActivityScenario
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith

/** Run only on a disposable emulator with -e isolatedModelDiscardTest true. */
@RunWith(AndroidJUnit4::class)
class ModelDownloadDiscardDeviceTest {
    @Test
    fun discardingPausedUpdatePreservesInstalledWeightsAndAnotherDownload() {
        val instrumentation = InstrumentationRegistry.getInstrumentation()
        assumeTrue(InstrumentationRegistry.getArguments().getString("isolatedModelDiscardTest") == "true")
        val app = instrumentation.targetContext.applicationContext
        LlamaEngine.getInstance(app)
        runBlocking { withTimeout(30_000) { LlamaEngine.awaitBackendProbed() } }
        val backend = LlamaEngine.getActiveBackend()
        val model = LlamaEngine.getSelectedModel(app)
        val other = ModelInfo.availableModelsFor(backend).first {
            it.id != model.id && it.effectiveDirName != model.effectiveDirName
        }
        val modelRoot = File(ModelStorage.modelDir(app))
        val installed = File(modelRoot, model.effectiveDirName)
        val staging = File(modelRoot, "downloads/${model.effectiveDirName}")
        val otherStaging = File(modelRoot, "downloads/${other.effectiveDirName}")
        assumeTrue(!installed.exists() && !staging.exists() && !otherStaging.exists())
        assumeTrue(!ModelDownloadController.isRunning)

        fun write(root: File, relative: String, contents: String): File =
            File(root, relative).apply {
                parentFile!!.mkdirs()
                writeText(contents)
            }

        val oldWeight = write(installed, model.ggufFileName, "old installed bytes")
        write(staging, "payload/${model.ggufFileName}.tmp", "partial new bytes")
        write(staging, "payload/experts/layer_000.bin", "new verified shard")
        val otherPartial = write(otherStaging, "payload/other.gguf.tmp", "another download")
        val paused = LlamaEngine.Companion.DownloadProgress("paused", 20L, 100L)
        try {
            ActivityScenario.launch(MainActivity::class.java).use { scenario ->
                scenario.onActivity { activity ->
                    ModelDownloadController.markPaused(model.id, paused)
                    ModelDownloadController.markStarted(other.id)
                    ModelDownloadController.publishProgress(other.id, "other model", 0.5f)
                    assertTrue(ModelDownloadService.discard(activity, model.id, backend = backend))
                }
                val deadline = SystemClock.elapsedRealtime() + 15_000
                while (SystemClock.elapsedRealtime() < deadline &&
                    ModelDownloadController.statusFor(model.id) !is ModelDownloadController.Status.Cancelled &&
                    ModelDownloadController.statusFor(model.id) !is ModelDownloadController.Status.Failed
                ) {
                    SystemClock.sleep(50)
                }

                assertTrue(ModelDownloadController.statusFor(model.id) is ModelDownloadController.Status.Cancelled)
                assertEquals("old installed bytes", oldWeight.readText())
                assertFalse(staging.exists())
                assertEquals("another download", otherPartial.readText())
                assertEquals(
                    ModelDownloadController.Status.Running(other.id, "other model", 0.5f),
                    ModelDownloadController.statusFor(other.id),
                )
            }
        } finally {
            if (ModelDownloadController.isRunning(model.id)) ModelDownloadController.markCancelled(model.id)
            if (ModelDownloadController.isRunning(other.id)) ModelDownloadController.markCancelled(other.id)
            ModelDownloadController.clearTerminal(model.id)
            ModelDownloadController.clearTerminal(other.id)
            installed.deleteRecursively()
            staging.deleteRecursively()
            otherStaging.deleteRecursively()
        }
    }
}
