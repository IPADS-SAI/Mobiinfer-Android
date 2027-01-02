package com.mobiinfer.demo

import java.io.File
import org.junit.Assert.assertEquals
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

class LocalModelImportMetadataTest {
    @get:Rule val temp = TemporaryFolder()

    private fun entry(path: String, bytes: ByteArray) =
        LocalModelImport.Entry(path, bytes.size.toLong()) { bytes.inputStream() }

    /** gguf-split names a single-shard output `-00001-of-00001.gguf` with split.count = 1. */
    @Test
    fun singleShardGgufSplitOutputCanBeImported() {
        val root = temp.newFolder()
        val bytes = GgufBuilder().addString("general.architecture", "llama").addSplit(0, 1).build("w")
        val name = "demo-Q4_K_M-00001-of-00001.gguf"
        val directory = LocalModelImport.copy(
            root, LocalModelImport.Plan("m", listOf(entry(name, bytes))), {}, {}, { Long.MAX_VALUE },
        )
        assertEquals(name, ScannedModelRegistry.scanRoot(root).single().ggufFileName)
        assertEquals(name, ScannedModelRegistry.directModel(File(directory, name))?.ggufFileName)
    }
}
