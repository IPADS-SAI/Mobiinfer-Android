package com.mobiinfer.demo

import android.graphics.Bitmap
import android.graphics.Color
import android.media.ExifInterface
import android.net.Uri
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File

@RunWith(AndroidJUnit4::class)
class StagedImageOrientationTest {
    @Test
    fun sampledPreviewHonorsMirroringAndRotation() {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val file = File.createTempFile("staged-", ".jpg", context.cacheDir)
        val source = Bitmap.createBitmap(640, 320, Bitmap.Config.ARGB_8888)
        try {
            source.eraseColor(Color.BLUE)
            source.setPixels(IntArray(320 * 320) { Color.RED }, 0, 320, 0, 0, 320, 320)
            file.outputStream().use { assertTrue(source.compress(Bitmap.CompressFormat.JPEG, 95, it)) }
            for (orientation in 1..8) {
                ExifInterface(file.path).apply {
                    setAttribute(ExifInterface.TAG_ORIENTATION, orientation.toString())
                    saveAttributes()
                }
                val preview = MediaAttachmentHelper.decodeStagedImagePreview(context, Uri.fromFile(file))
                val image = preview.thumbnail
                try {
                    val rotated = orientation >= 5
                    assertEquals(if (rotated) 320 else 640, preview.originalWidth)
                    assertEquals(if (rotated) 640 else 320, preview.originalHeight)
                    assertEquals(rotated, image.width < image.height)
                    assertTrue(maxOf(image.width, image.height) < 640)
                    val pixel = image.getPixel(image.width / 4, image.height / 4)
                    assertEquals("EXIF $orientation", orientation in listOf(1, 4, 5, 6),
                        Color.red(pixel) > Color.blue(pixel))
                } finally {
                    image.recycle()
                }
            }
        } finally {
            source.recycle()
            file.delete()
        }
    }
}
