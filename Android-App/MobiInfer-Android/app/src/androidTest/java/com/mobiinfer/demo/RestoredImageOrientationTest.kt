package com.mobiinfer.demo

import android.graphics.Bitmap
import android.graphics.Color
import android.media.ExifInterface
import android.net.Uri
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File

@RunWith(AndroidJUnit4::class)
class RestoredImageOrientationTest {
    @Test
    fun reopenedConversationImageHonorsMirroringAndRotation() {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val file = File.createTempFile("restored-", ".jpg", context.cacheDir)
        val source = Bitmap.createBitmap(640, 320, Bitmap.Config.ARGB_8888)
        try {
            val colors = listOf(Color.RED, Color.GREEN, Color.BLUE, Color.YELLOW)
            colors.forEachIndexed { i, color ->
                source.setPixels(IntArray(320 * 160) { color }, 0, 320,
                    (i % 2) * 320, (i / 2) * 160, 320, 160)
            }
            // Source quadrants in display order (top left to bottom right) for EXIF 1..8.
            val expected = listOf("0123", "1032", "3210", "2301", "0213", "2031", "3120", "1302")
            file.outputStream().use { assertTrue(source.compress(Bitmap.CompressFormat.JPEG, 95, it)) }
            for (orientation in 1..8) {
                ExifInterface(file.path).apply {
                    setAttribute(ExifInterface.TAG_ORIENTATION, orientation.toString())
                    saveAttributes()
                }
                // The decoder used for saved conversations (drawer reopen, app restart).
                val image = ConversationStore.decodeBitmap(context, Uri.fromFile(file).toString())
                assertNotNull("EXIF $orientation", image)
                try {
                    val rotated = orientation >= 5
                    assertEquals("EXIF $orientation width", if (rotated) 320 else 640, image!!.width)
                    assertEquals("EXIF $orientation height", if (rotated) 640 else 320, image.height)
                    expected[orientation - 1].forEachIndexed { i, quadrant ->
                        val pixel = image.getPixel(image.width * (1 + 2 * (i % 2)) / 4,
                            image.height * (1 + 2 * (i / 2)) / 4)
                        // Ignore JPEG rounding, compare the high bit per channel.
                        val mask = 0x00808080
                        assertEquals("EXIF $orientation corner $i",
                            colors[quadrant.digitToInt()] and mask, pixel and mask)
                    }
                } finally {
                    image?.recycle()
                }
            }
        } finally {
            source.recycle()
            file.delete()
        }
    }
}
