package com.mobiinfer.demo

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.async
import kotlinx.coroutines.delay
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test
import java.io.IOException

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

    @Test
    fun detectsChinaLocaleOrTimezoneAndOrdersManifestUrlsAccordingly() {
        assertTrue(ApkMirrorSelector.isLikelyChinaLocaleOrTimezone("zh", "America/Los_Angeles"))
        assertTrue(ApkMirrorSelector.isLikelyChinaLocaleOrTimezone("zh-CN", "UTC"))
        assertTrue(ApkMirrorSelector.isLikelyChinaLocaleOrTimezone("en", "Asia/Shanghai"))
        assertTrue(ApkMirrorSelector.isLikelyChinaLocaleOrTimezone("en", "Asia/Chongqing"))
        assertTrue(ApkMirrorSelector.isLikelyChinaLocaleOrTimezone("en", "Asia/Harbin"))
        assertTrue(ApkMirrorSelector.isLikelyChinaLocaleOrTimezone("en", "Asia/Urumqi"))
        assertTrue(ApkMirrorSelector.isLikelyChinaLocaleOrTimezone("en", "PRC"))

        assertFalse(ApkMirrorSelector.isLikelyChinaLocaleOrTimezone("en", "America/Los_Angeles"))
        assertFalse(ApkMirrorSelector.isLikelyChinaLocaleOrTimezone("en", "Europe/Berlin"))
        assertFalse(ApkMirrorSelector.isLikelyChinaLocaleOrTimezone("en", "Asia/Tokyo"))
        assertFalse(ApkMirrorSelector.isLikelyChinaLocaleOrTimezone("en", "Asia/Hong_Kong"))
        assertFalse(ApkMirrorSelector.isLikelyChinaLocaleOrTimezone("en", "UTC"))
        assertFalse(ApkMirrorSelector.isLikelyChinaLocaleOrTimezone(null, null))

        val primary = "https://primary.example.com/update.json"
        val global = ApkMirrorSelector.GLOBAL_MANIFEST_URL

        // China preference: primary first, global CDN second.
        assertEquals(
            listOf(primary, global),
            ApkMirrorSelector.orderManifestUrls(
                primaryUrl = primary,
                fallbackUrls = listOf(global, "http://insecure.example.com/update.json", primary),
                preferGlobal = false,
            ),
        )

        // Overseas/global preference: global CDN first, primary second.
        assertEquals(
            listOf(global, primary),
            ApkMirrorSelector.orderManifestUrls(
                primaryUrl = primary,
                fallbackUrls = listOf(global, "https://user:pass@evil.example.com/u.json"),
                preferGlobal = true,
            ),
        )

        // Deduplicates when primary already equals the global URL.
        assertEquals(
            listOf(global),
            ApkMirrorSelector.orderManifestUrls(
                primaryUrl = global,
                fallbackUrls = listOf(global),
                preferGlobal = true,
            ),
        )
    }

    @Test
    fun ranksMirrorsByFastestProbeWhilePreservingFailedAnd405FallbacksInOriginalOrder() {
        val m1 = "https://gitcode.com/example/repo/releases/download/v0.5.7/app.apk"
        val m2 = "https://github.com/example/repo/releases/download/v0.5.7/app.apk"
        val m3 = "https://cdn.example.org/releases/v0.5.7/app.apk"
        val m4 = "https://backup.example.org/releases/v0.5.7/app.apk"

        assertTrue(ApkMirrorSelector.isReachableProbeStatus(200))
        assertTrue(ApkMirrorSelector.isReachableProbeStatus(206))
        assertFalse(ApkMirrorSelector.isReachableProbeStatus(405))
        assertFalse(ApkMirrorSelector.isReachableProbeStatus(404))
        assertFalse(ApkMirrorSelector.isReachableProbeStatus(500))

        val ranked = ApkMirrorSelector.rankMirrorsByProbe(
            mirrors = listOf(
                m1,
                "http://downgrade.example.com/app.apk",
                m2,
                m3,
                m2, // duplicate
                m4,
            ),
            probeResults = mapOf(
                // m1 blocks HEAD with 405 -> must stay as fallback (never dropped!)
                m1 to MirrorProbeResult(url = m1, reachable = false, rttMs = 40L, httpStatus = 405),
                // m2 succeeds slowly
                m2 to MirrorProbeResult(url = m2, reachable = true, rttMs = 450L, httpStatus = 200),
                // m3 succeeds fastest
                m3 to MirrorProbeResult(url = m3, reachable = true, rttMs = 110L, httpStatus = 206),
                // m4 timed out / unprobed -> preserved after m1 in original order
            ),
        )

        assertEquals(listOf(m3, m2, m1, m4), ranked)
    }

    @Test
    fun probeAndRankMirrorsSelectsFastestConcurrentlyAndRetainsTimedOutOrErrorFallbacks() = runBlocking {
        val slowMirror = "https://gitcode.com/example/repo/releases/download/v0.5.7/app.apk"
        val fastMirror = "https://github.com/example/repo/releases/download/v0.5.7/app.apk"
        val errMirror = "https://err.example.org/releases/v0.5.7/app.apk"
        val hungMirror = "https://hung.example.org/releases/v0.5.7/app.apk"

        val ranked = ApkUpdater.probeAndRankMirrors(
            mirrors = listOf(slowMirror, fastMirror, errMirror, hungMirror, fastMirror),
            budgetMs = 300L,
            probe = { url ->
                when (url) {
                    slowMirror -> {
                        delay(80L)
                        MirrorProbeResult(url = url, reachable = true, rttMs = 380L, httpStatus = 200)
                    }
                    fastMirror -> {
                        delay(20L)
                        MirrorProbeResult(url = url, reachable = true, rttMs = 95L, httpStatus = 200)
                    }
                    errMirror -> throw IOException("HEAD refused")
                    hungMirror -> {
                        delay(5_000L) // exceeds 300ms budget
                        MirrorProbeResult(url = url, reachable = true, rttMs = 5_000L, httpStatus = 200)
                    }
                    else -> MirrorProbeResult(url = url, reachable = false)
                }
            },
        )

        // fastMirror (95ms) -> slowMirror (380ms) -> failed/timed-out in original order (errMirror, hungMirror)
        assertEquals(listOf(fastMirror, slowMirror, errMirror, hungMirror), ranked)

        // Single mirror skips probing completely.
        var probeCalls = 0
        val single = ApkUpdater.probeAndRankMirrors(
            mirrors = listOf(fastMirror),
            budgetMs = 300L,
            probe = { url ->
                probeCalls++
                MirrorProbeResult(url = url, reachable = true, rttMs = 10L, httpStatus = 200)
            },
        )
        assertEquals(listOf(fastMirror), single)
        assertEquals(0, probeCalls)
    }

    @Test
    fun probeAndRankMirrorsRethrowsOuterCancellation() = runBlocking {
        val m1 = "https://gitcode.com/example/repo/releases/download/v0.5.7/app.apk"
        val m2 = "https://github.com/example/repo/releases/download/v0.5.7/app.apk"
        val entered = CompletableDeferred<Unit>()

        val job = async {
            ApkUpdater.probeAndRankMirrors(
                mirrors = listOf(m1, m2),
                budgetMs = 5_000L,
                probe = {
                    entered.complete(Unit)
                    delay(10_000L)
                    MirrorProbeResult(url = it, reachable = true, rttMs = 10L, httpStatus = 200)
                },
            )
        }

        entered.await()
        job.cancel(CancellationException("user cancelled download"))
        try {
            job.await()
            fail("Expected CancellationException to propagate")
        } catch (_: CancellationException) {
            // Expected: outer cancellation is never swallowed.
        }
    }
}
