package com.mobiinfer.demo

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

class MiniCPMApplicationTest {
    @get:Rule val temporaryFolder = TemporaryFolder()

    @Test
    fun pipelineCacheRetentionCountsOnlyPublishedCacheFiles() {
        val namesByAge = listOf(
            "vkpc-v1-old.bin",
            "vkpc-v1-previous.bin",
            "vkpc-v1-latest.bin",
            "vkpc-v1-latest.bin.lock",
            "vkpc-v1-latest.bin.tmp",
        )
        namesByAge.forEachIndexed { index, name ->
            val entry = temporaryFolder.newFile(name)
            assertTrue(entry.setLastModified(1_000L * (index + 1)))
        }
        MiniCPMApplication.pruneVulkanPipelineCaches(temporaryFolder.root)
        assertEquals(namesByAge.drop(1).toSet(), temporaryFolder.root.list().orEmpty().toSet())
    }
}
