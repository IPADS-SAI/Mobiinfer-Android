package com.mobiinfer.demo

import android.content.Context
import android.security.keystore.KeyGenParameterSpec
import android.security.keystore.KeyProperties
import androidx.annotation.WorkerThread
import java.io.File
import java.security.KeyStore
import javax.crypto.Cipher
import javax.crypto.KeyGenerator
import javax.crypto.SecretKey
import javax.crypto.spec.GCMParameterSpec

/** Only the user-supplied Chat Local API key belongs here, never the internal loopback token. */
internal class LocalApiKeyStore(
    private val noBackupDir: () -> File,
    private val wrappingKey: WrappingKey,
) {
    constructor(context: Context) : this(
        { context.noBackupFilesDir },
        AndroidWrappingKey("com.mobiinfer.demo.local_api_key.v1"),
    )

    interface WrappingKey {
        fun generate(): SecretKey
        fun load(): SecretKey
        fun delete()
    }

    class AndroidWrappingKey(private val alias: String) : WrappingKey {
        private fun keyStore() = KeyStore.getInstance("AndroidKeyStore").apply { load(null) }

        override fun generate(): SecretKey {
            val generator = KeyGenerator.getInstance(KeyProperties.KEY_ALGORITHM_AES, "AndroidKeyStore")
            generator.init(
                KeyGenParameterSpec.Builder(alias, KeyProperties.PURPOSE_ENCRYPT or KeyProperties.PURPOSE_DECRYPT)
                    .setBlockModes(KeyProperties.BLOCK_MODE_GCM)
                    .setEncryptionPaddings(KeyProperties.ENCRYPTION_PADDING_NONE)
                    .setKeySize(256)
                    .build()
            )
            return generator.generateKey()
        }

        override fun load(): SecretKey = checkNotNull(keyStore().getKey(alias, null) as? SecretKey)

        override fun delete() = keyStore().deleteEntry(alias)
    }

    class InvalidInput : IllegalArgumentException()

    private fun keyDirectory() = File(noBackupDir().canonicalFile, DIRECTORY)

    // An interrupted write or a missing record inside the directory must never mean "no auth".
    @WorkerThread
    fun hasSavedKey(): Boolean = synchronized(lock) {
        DIRECTORY in checkNotNull(noBackupDir().list())
    }

    /**
     * Carries no plaintext across model loading, LAN changes, or vision reloads.
     * A failed read is distinct from an explicitly unauthenticated listener.
     */
    class Selection internal constructor(
        private val store: LocalApiKeyStore,
        val requiresKey: Boolean,
    ) {
        @WorkerThread
        fun read(): String? = try {
            store.read(requiresKey)
        } catch (_: Exception) {
            null
        }
    }

    @WorkerThread
    fun prepareForStart(input: String, useSavedKey: Boolean): Selection = synchronized(lock) {
        // Do not let stale UI state silently disable authentication or overwrite a newly saved key.
        check(hasSavedKey() == useSavedKey)
        if (input.isNotEmpty()) save(normalizedKey(input), replacing = useSavedKey)
        Selection(this, requiresKey = useSavedKey || input.isNotEmpty())
    }

    private fun save(key: String, replacing: Boolean) {
        val dir = keyDirectory()
        if (replacing) check(dir.isDirectory && dir.canonicalFile == dir)
        // Rotating the wrapping key before a successful rename would orphan the previous record.
        val cipher = Cipher.getInstance(TRANSFORMATION)
        cipher.init(Cipher.ENCRYPT_MODE, if (replacing) wrappingKey.load() else wrappingKey.generate())
        val iv = cipher.iv
        check(iv.size == IV_BYTES)
        val bytes = key.toByteArray()
        val encrypted = try {
            cipher.doFinal(bytes)
        } finally {
            bytes.fill(0)
        }
        if (!replacing) check(dir.mkdir())
        val pending = File(dir, PENDING)
        try {
            check(pending.canonicalFile == pending)
            pending.outputStream().use {
                it.write(VERSION)
                it.write(iv)
                it.write(encrypted)
                it.fd.sync()
            }
            check(pending.renameTo(File(dir, RECORD)))
        } finally {
            pending.delete()
            if (!replacing && !File(dir, RECORD).exists()) dir.delete()
        }
    }

    private fun read(requiresKey: Boolean): String = synchronized(lock) {
        check(hasSavedKey() == requiresKey)
        if (!requiresKey) return ""
        val record = File(keyDirectory(), RECORD)
        check(record.isFile && record.canonicalFile == record)
        check(record.length() in (OVERHEAD + 1L)..(OVERHEAD + MAX_KEY_BYTES).toLong())
        val data = record.readBytes()
        check(data.first().toInt() == VERSION)
        val cipher = Cipher.getInstance(TRANSFORMATION)
        cipher.init(Cipher.DECRYPT_MODE, wrappingKey.load(), GCMParameterSpec(TAG_BITS, data, 1, IV_BYTES))
        val offset = 1 + IV_BYTES
        val bytes = cipher.doFinal(data, offset, data.size - offset)
        try {
            val key = bytes.decodeToString(throwOnInvalidSequence = true)
            check(key.isNotEmpty() && key == key.trim() && key.none { it.isISOControl() })
            key
        } finally {
            bytes.fill(0)
        }
    }

    @WorkerThread
    fun forget() = synchronized(lock) {
        val dir = keyDirectory()
        if (hasSavedKey()) {
            if (dir.isDirectory && dir.canonicalFile == dir) {
                File(dir, RECORD).delete()
                File(dir, PENDING).delete()
            }
            check(dir.delete())
        }
        // The ciphertext is gone even if Keystore is unavailable. A new save generates a fresh key.
        try {
            wrappingKey.delete()
        } catch (_: Exception) {
            // Forget must still work when the wrapping key has been invalidated.
        }
    }

    private fun normalizedKey(input: String): String {
        val key = input.trim()
        if (key.isEmpty() || key.length > MAX_KEY_BYTES || input.any { it.isISOControl() }) throw InvalidInput()
        val encoded = key.toByteArray()
        try {
            if (encoded.size > MAX_KEY_BYTES || encoded.decodeToString() != key) throw InvalidInput()
            return key
        } finally {
            encoded.fill(0)
        }
    }

    private companion object {
        // Serialize across controller instances, including a save racing with rotation.
        val lock = Any()
        const val DIRECTORY = "local_api_key"
        const val RECORD = "key"
        const val PENDING = "key.tmp"
        const val TRANSFORMATION = "AES/GCM/NoPadding"
        const val VERSION = 1
        const val IV_BYTES = 12
        const val TAG_BITS = 128
        const val OVERHEAD = 1 + IV_BYTES + TAG_BITS / 8
        // cpp-httplib's 8192-byte header line limit includes "Authorization: Bearer " and CRLF.
        const val MAX_KEY_BYTES = 8192 - 24
    }
}
