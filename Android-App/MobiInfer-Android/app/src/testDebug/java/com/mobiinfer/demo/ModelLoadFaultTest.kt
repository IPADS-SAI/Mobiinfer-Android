package com.mobiinfer.demo

import java.io.File
import org.junit.Assert.*
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

class ModelLoadFaultTest {
    @get:Rule val files = TemporaryFolder()

    @Test fun oneShotMarkerMustMatchModelBackendAndLoadStage() {
        val marker = File(files.root, "mobiinfer-fail-load-once")
        val gpu = RuntimeBackend.GPU_VULKAN
        val id = "qwen3-vl-4b-instruct"
        for (stage in listOf("BEFORE_LOAD", "MODEL", "PREPARE")) {
            marker.writeText("$id GPU_VULKAN $stage\n")
            ModelLoadFault.check(files.root, "other", gpu, stage)
            ModelLoadFault.check(files.root, id, RuntimeBackend.CPU, stage)
            ModelLoadFault.check(files.root, id, gpu, "VISION")
            assertTrue(marker.isFile)
            val failure = runCatching { ModelLoadFault.check(files.root, id, gpu, stage) }.exceptionOrNull()
            assertTrue(failure is NativeLoadException)
            assertFalse(marker.exists())
            assertTrue(ModelLoadFallback.Attempt(gpu, true).canRecover(failure as NativeLoadException))
            ModelLoadFault.check(files.root, id, gpu, stage)
        }
    }
}
