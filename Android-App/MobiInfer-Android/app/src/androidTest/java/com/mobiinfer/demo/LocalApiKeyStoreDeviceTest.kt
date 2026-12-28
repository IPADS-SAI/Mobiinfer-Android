package com.mobiinfer.demo

import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File
import java.security.KeyStore
import java.util.UUID

/** Dedicated storage and alias so even model-backed tests never use an installed user's key. */
internal class IsolatedLocalApiKey : AutoCloseable {
    val alias = "local-api-key-test-${UUID.randomUUID()}"
    val root = File(InstrumentationRegistry.getInstrumentation().targetContext.noBackupFilesDir, alias)
        .also { check(it.mkdir()) }

    fun store() = LocalApiKeyStore({ root }, LocalApiKeyStore.AndroidWrappingKey(alias))

    override fun close() {
        root.deleteRecursively()
        LocalApiKeyStore.AndroidWrappingKey(alias).delete()
    }
}

@RunWith(AndroidJUnit4::class)
class LocalApiKeyStoreDeviceTest {
    @Test
    fun androidKeystoreRoundTripAndLostKeyRecoveryUseIsolatedStorage() {
        IsolatedLocalApiKey().use { isolated ->
            val keyStore = KeyStore.getInstance("AndroidKeyStore").apply { load(null) }
            val first = UUID.randomUUID().toString()
            val second = UUID.randomUUID().toString()
            assertFalse(isolated.store().hasSavedKey())
            val selection = isolated.store().prepareForStart(first, useSavedKey = false)
            assertEquals(first, selection.read())
            assertNull(keyStore.getKey(isolated.alias, null).encoded)
            val file = isolated.root.walkTopDown().single { it.isFile }
            assertFalse(file.readBytes().decodeToString().contains(first))
            assertEquals(first, isolated.store().prepareForStart("", useSavedKey = true).read())
            assertEquals(second, isolated.store().prepareForStart(second, useSavedKey = true).read())
            assertFalse(file.readBytes().decodeToString().contains(second))
            keyStore.deleteEntry(isolated.alias)
            assertNull(isolated.store().prepareForStart("", useSavedKey = true).read())
            assertFalse(keyStore.containsAlias(isolated.alias))
            isolated.store().forget()
            assertFalse(isolated.store().hasSavedKey())
            isolated.store().prepareForStart(first, useSavedKey = false)
            isolated.store().forget()
            assertFalse(keyStore.containsAlias(isolated.alias))
            assertTrue(isolated.root.listFiles()!!.isEmpty())
        }
    }
}
