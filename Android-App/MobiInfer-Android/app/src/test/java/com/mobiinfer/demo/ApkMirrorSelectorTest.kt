package com.mobiinfer.demo

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class ApkMirrorSelectorTest {

    @Test
    fun normalizesMirrorsPreservingPriorityOrderAndRejectingNonHttps() {
        val primary = "https://gitcode.com/example/repo/releases/download/v0.5.7/app.apk"
        val fallback = "https://github.com/example/repo/releases/download/v0.5.7/app.apk"
        val normalized = ApkMirrorSelector.normalizeMirrorUrls(
            apkUrls = listOf(
                "http://insecure.example.com/app.apk",
                "  $primary  ",
                "file:///sdcard/app.apk",
                "javascript:alert(1)",
                "https:///missing-host.apk",
                "https://user:pass@evil.example.com/app.apk",
                "https://trusted.example.com@evil.example.com/app.apk",
                "https://@evil.example.com/app.apk",
                "https://evil.example.com/app.apk\r\nX-Injected: 1",
                primary, // duplicate
                fallback
            ),
            fallbackSingleUrl = "https://mirror.example.org/app.apk"
        )
        assertEquals(
            listOf(primary, fallback, "https://mirror.example.org/app.apk"),
            normalized
        )
    }

    @Test
    fun validatesSha256HexFormatAndCaseInsensitiveEquality() {
        val lower = "a".repeat(64)
        val upper = "A".repeat(64)
        val other = "a".repeat(63) + "b"

        assertTrue(ApkMirrorSelector.isValidSha256Hex(lower))
        assertTrue(ApkMirrorSelector.isValidSha256Hex(upper))
        assertFalse(ApkMirrorSelector.isValidSha256Hex(null))
        assertFalse(ApkMirrorSelector.isValidSha256Hex(""))
        assertFalse(ApkMirrorSelector.isValidSha256Hex("a".repeat(63)))
        assertFalse(ApkMirrorSelector.isValidSha256Hex("a".repeat(65)))
        assertFalse(ApkMirrorSelector.isValidSha256Hex("g".repeat(64)))

        assertTrue(ApkMirrorSelector.matchesSha256(lower, upper))
        assertFalse(ApkMirrorSelector.matchesSha256(lower, other))
        assertFalse(ApkMirrorSelector.matchesSha256("invalid", lower))
    }

    @Test
    fun enforcesHttpsOnlyRedirectsAndHopCaps() {
        val start = "https://gitcode.com/example/repo/releases/download/v0.5.7/app.apk"

        // Absolute HTTPS redirect succeeds.
        assertEquals(
            "https://cdn.example.net/objects/app.apk",
            ApkMirrorSelector.resolveSafeRedirect(
                currentUrl = start,
                locationHeader = "https://cdn.example.net/objects/app.apk",
                hopCount = 0
            )
        )

        // Relative redirect stays HTTPS.
        assertEquals(
            "https://gitcode.com/cdn/app.apk",
            ApkMirrorSelector.resolveSafeRedirect(
                currentUrl = start,
                locationHeader = "/cdn/app.apk",
                hopCount = 1
            )
        )

        // HTTPS -> HTTP downgrade MUST be blocked.
        assertNull(
            ApkMirrorSelector.resolveSafeRedirect(
                currentUrl = start,
                locationHeader = "http://cdn.example.net/objects/app.apk",
                hopCount = 0
            )
        )

        // Non-HTTPS scheme or CRLF injection MUST be blocked.
        assertNull(
            ApkMirrorSelector.resolveSafeRedirect(
                currentUrl = start,
                locationHeader = "file:///etc/hosts",
                hopCount = 0
            )
        )
        assertNull(
            ApkMirrorSelector.resolveSafeRedirect(
                currentUrl = start,
                locationHeader = "https://cdn.example.net/a\r\nb.apk",
                hopCount = 0
            )
        )

        // Protocol-relative and absolute credential/@-spoofing redirects MUST be blocked.
        assertNull(
            ApkMirrorSelector.resolveSafeRedirect(
                currentUrl = start,
                locationHeader = "//user:pass@evil.example.com/app.apk",
                hopCount = 0
            )
        )
        assertNull(
            ApkMirrorSelector.resolveSafeRedirect(
                currentUrl = start,
                locationHeader = "https://trusted.example.com@evil.example.com/app.apk",
                hopCount = 0
            )
        )

        // Exceeding MAX_REDIRECT_HOPS MUST be blocked.
        assertNull(
            ApkMirrorSelector.resolveSafeRedirect(
                currentUrl = start,
                locationHeader = "https://cdn.example.net/app.apk",
                hopCount = ApkMirrorSelector.MAX_REDIRECT_HOPS
            )
        )

        assertTrue(ApkMirrorSelector.isRedirectStatus(301))
        assertTrue(ApkMirrorSelector.isRedirectStatus(302))
        assertTrue(ApkMirrorSelector.isRedirectStatus(307))
        assertTrue(ApkMirrorSelector.isRedirectStatus(308))
        assertFalse(ApkMirrorSelector.isRedirectStatus(200))
    }
}
