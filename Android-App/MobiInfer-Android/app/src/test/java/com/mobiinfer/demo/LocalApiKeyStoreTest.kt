package com.mobiinfer.demo

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import javax.crypto.KeyGenerator
import javax.crypto.SecretKey

class LocalApiKeyStoreTest {
    @get:Rule val dir = TemporaryFolder()
    private val wrappingKey = TestWrappingKey()
    private fun store() = LocalApiKeyStore({ dir.root }, wrappingKey)
    private fun record() = dir.root.walkTopDown().single { it.isFile }

    @Test
    fun emptyInputWithoutSavedKeyDoesNotCreateFilesOrAccessKeystore() {
        wrappingKey.available = false
        assertFalse(store().hasSavedKey())
        assertEquals("", store().prepareForStart("", useSavedKey = false).read())
        assertTrue(dir.root.listFiles()!!.isEmpty())
    }

    @Test
    fun startSavesAndReusesCustomKeyUntilReplacedOrCleared() {
        val first = "reusable-test-key-密钥"
        val selected = store().prepareForStart("  $first  ", useSavedKey = false)
        assertTrue(selected.requiresKey)
        assertTrue(store().hasSavedKey())
        val encrypted = record().readBytes()
        assertFalse(encrypted.decodeToString().contains(first))
        assertEquals(first, selected.read())
        assertEquals(first, store().prepareForStart("", useSavedKey = true).read())
        assertThrows(IllegalStateException::class.java) { store().prepareForStart("", useSavedKey = false) }
        assertThrows(IllegalStateException::class.java) { store().prepareForStart("changed", useSavedKey = false) }
        assertEquals(first, selected.read())

        val next = store().prepareForStart("replacement", useSavedKey = true)
        assertFalse(encrypted.contentEquals(record().readBytes()))
        assertEquals("replacement", next.read())
        assertEquals("replacement", store().prepareForStart("", useSavedKey = true).read())
        store().forget()
        assertNull(next.read())
        assertFalse(store().hasSavedKey())
        assertTrue(dir.root.listFiles()!!.isEmpty())
        assertNull(wrappingKey.current)
        assertThrows(IllegalStateException::class.java) { store().prepareForStart("", useSavedKey = true) }
        assertEquals("", store().prepareForStart("", useSavedKey = false).read())
    }

    @Test
    fun failedReplacementPreservesWorkingRecordAndCannotSilentlyStartWithAnotherKey() {
        val existing = store().prepareForStart("original", useSavedKey = false)
        val file = record()
        val original = file.readBytes()
        wrappingKey.available = false
        assertThrows(IllegalStateException::class.java) { store().prepareForStart("new", useSavedKey = true) }
        wrappingKey.available = true
        assertTrue(original.contentEquals(file.readBytes()))
        assertEquals("original", existing.read())
        val pending = File(file.parentFile, "key.tmp")
        assertTrue(pending.mkdir())
        assertThrows(java.io.IOException::class.java) { store().prepareForStart("new", useSavedKey = true) }
        assertTrue(original.contentEquals(file.readBytes()))
        assertEquals("original", store().prepareForStart("", useSavedKey = true).read())
    }

    @Test
    fun malformedInputNeverBecomesAnUnauthenticatedStart() {
        val invalid = LocalApiKeyStore.InvalidInput::class.java
        for (input in listOf("   ", "\t", "a\u0000b", "a\r\nb", "\uD800", "密".repeat(3000))) {
            assertThrows(invalid) { store().prepareForStart(input, useSavedKey = false) }
        }
        assertFalse(store().hasSavedKey())
        assertNull(wrappingKey.current)
    }

    @Test
    fun corruptionOrInterruptedWriteRequiresForgetAndCannotDisableAuthentication() {
        store().prepareForStart("synthetic-key", useSavedKey = false)
        val file = record()
        val bytes = file.readBytes()
        bytes[bytes.lastIndex] = (bytes.last().toInt() xor 1).toByte()
        file.writeBytes(bytes)
        assertNull(store().prepareForStart("", useSavedKey = true).read())
        file.writeBytes(byteArrayOf(1))
        assertNull(store().prepareForStart("", useSavedKey = true).read())
        assertTrue(file.delete())
        assertTrue(store().hasSavedKey())
        assertNull(store().prepareForStart("", useSavedKey = true).read())
        assertThrows(IllegalStateException::class.java) { store().prepareForStart("", useSavedKey = false) }
        store().forget()
        assertFalse(store().hasSavedKey())
    }

    @Test
    fun keystoreFailureNeverFallsBackToPlaintextOrGeneratesAReplacementOnRead() {
        wrappingKey.available = false
        assertThrows(IllegalStateException::class.java) { store().prepareForStart("synthetic-key", useSavedKey = false) }
        assertTrue(dir.root.listFiles()!!.isEmpty())
        wrappingKey.available = true
        store().prepareForStart("synthetic-key", useSavedKey = false)
        wrappingKey.delete()
        assertNull(store().prepareForStart("", useSavedKey = true).read())
        assertNull(wrappingKey.current)
        wrappingKey.available = false
        assertTrue(store().hasSavedKey())
        assertNull(store().prepareForStart("", useSavedKey = true).read())
        store().forget()
        assertFalse(store().hasSavedKey())
    }

    @Test
    fun inaccessibleStorageAndFailedForgetAreNotTreatedAsAnEmptyStore() {
        val file = dir.newFile()
        val inaccessible = LocalApiKeyStore({ file }, wrappingKey)
        assertThrows(IllegalStateException::class.java) { inaccessible.hasSavedKey() }
        assertThrows(IllegalStateException::class.java) { inaccessible.prepareForStart("", useSavedKey = false) }
        val otherDir = dir.newFolder()
        val store = LocalApiKeyStore({ otherDir }, wrappingKey)
        store.prepareForStart("synthetic-key", useSavedKey = false)
        val obstruction = File(otherDir.listFiles()!!.single(), "unrelated")
        assertTrue(obstruction.createNewFile())
        assertThrows(IllegalStateException::class.java) { store.forget() }
        assertTrue(store.hasSavedKey())
        assertTrue(obstruction.delete())
        store.forget()
        assertFalse(store.hasSavedKey())
    }
}

internal class TestWrappingKey : LocalApiKeyStore.WrappingKey {
    var available = true
    var current: SecretKey? = null
        private set

    override fun generate(): SecretKey {
        check(available)
        return KeyGenerator.getInstance("AES").apply { init(256) }.generateKey().also { current = it }
    }

    override fun load(): SecretKey {
        check(available)
        return checkNotNull(current)
    }

    override fun delete() {
        check(available)
        current = null
    }
}
