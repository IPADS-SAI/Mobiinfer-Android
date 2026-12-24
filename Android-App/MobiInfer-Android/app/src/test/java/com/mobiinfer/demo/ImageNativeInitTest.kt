package com.mobiinfer.demo

import java.util.concurrent.CancellationException
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertSame
import org.junit.Test

class ImageNativeInitTest {
    @Test fun missingLibraryAndJniSymbolsAreRecoverable() {
        for (diagnostic in listOf("dlopen failed: libimagegen.so not found", "No implementation found for nativeSetenv")) {
            val cause = UnsatisfiedLinkError(diagnostic)
            val failure = requireNotNull(imageNativeInitError({ "Install the full build" }) { throw cause })
            assertEquals("Install the full build", failure.exception.message)
            assertSame(cause, failure.exception.cause)
        }
    }

    @Test fun loadedLibraryNeedsNoFallback() {
        assertNull(imageNativeInitError({ error("unused") }) {})
    }

    @Test fun ordinaryExceptionsKeepTheirDetails() {
        val cause = IllegalStateException("setup failed")
        assertSame(cause, imageNativeInitError({ "unused" }) { throw cause }?.exception)
    }

    @Test(expected = CancellationException::class)
    fun cancellationPropagates() {
        imageNativeInitError({ "unused" }) { throw CancellationException() }
    }

    @Test(expected = OutOfMemoryError::class)
    fun fatalVmErrorsPropagate() {
        imageNativeInitError({ "unused" }) { throw OutOfMemoryError() }
    }
}
