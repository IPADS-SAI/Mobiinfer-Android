"""Offline tests for the Android Linux shell build inputs."""

import gzip
import hashlib
import io
import os
import sys
import tarfile
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import dependencies as deps
import prepare


class PrepareTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        region = patch.dict(os.environ, {"MOBI_LINUX_REGION": "cn"})
        region.start()
        self.addCleanup(region.stop)

    def test_offline_requires_a_matching_cached_digest(self):
        url, digest = prepare.ARCHIVES["alpine"]
        with patch("dependencies._open") as request:
            with self.assertRaises(FileNotFoundError):
                prepare.fetch("alpine", self.dir, offline=True)
            (self.dir / digest).write_bytes(b"wrong archive")
            with self.assertRaisesRegex(RuntimeError, "Invalid cached"):
                prepare.fetch("alpine", self.dir, offline=True)
            request.assert_not_called()
        self.assertIn("https://", url)

    def mock_response(self, data):
        response = io.BytesIO(data)
        response.status = 200
        return response

    def test_unverified_download_is_never_cached(self):
        with (
            patch(
                "dependencies._open",
                side_effect=lambda *_: self.mock_response(b"wrong"),
            ),
            self.assertRaisesRegex(RuntimeError, "Checksum mismatch"),
        ):
            prepare.fetch("proot", self.dir, offline=False)
        self.assertEqual(list(self.dir.iterdir()), [])

    def test_mirror_failure_falls_back_to_origin_and_offline_cache(self):
        data = b"contents"
        digest = hashlib.sha256(data).hexdigest()
        origin = "https://test.invalid/image"
        downloads = []

        def open_url(url, method, timeout):
            if method == "HEAD":
                raise OSError("No HEAD support")
            downloads.append(url)
            if url.startswith(deps.DOMESTIC_HOSTS[0]):
                raise TimeoutError
            return self.mock_response(data if url == origin else b"bad")

        with patch.dict(prepare.ARCHIVES, {"test": (origin, digest)}):
            with patch("dependencies._open", side_effect=open_url):
                prepare.fetch("test", self.dir, offline=False)
            self.assertEqual(downloads, [*deps.mirrors("test"), origin])
            self.assertEqual(
                prepare.fetch("test", self.dir, offline=True).read_bytes(), data
            )

    def test_first_successful_probe_wins_and_only_one_body_is_fetched(self):
        ready = threading.Event()
        content = b"alpine"
        data = ("https://test.invalid/archive", hashlib.sha256(content).hexdigest())
        with patch.dict(prepare.ARCHIVES, {"test": data}):
            slow, fast = deps.mirrors("test")
            downloads = []

            def open_url(url, method, timeout):
                if method == "HEAD" and url == slow:
                    ready.wait(2)
                if method == "GET":
                    downloads.append(url)
                    ready.set()
                return self.mock_response(content)

            with patch("dependencies._open", side_effect=open_url):
                prepare.fetch("test", self.dir, offline=False)
            self.assertEqual(downloads, [fast])

    def test_overseas_builds_only_use_the_original_without_probes(self):
        with patch(
            "dependencies._probe", side_effect=AssertionError("unexpected probe")
        ):
            for region, zone in [
                ("global", "Asia/Shanghai"),
                ("auto", "America/Chicago"),
                ("auto", "Europe/Berlin"),
                ("auto", "Asia/Taipei"),
            ]:
                with patch.dict(os.environ, {"MOBI_LINUX_REGION": region, "TZ": zone}):
                    for name, (origin, _) in deps.ARCHIVES.items():
                        self.assertEqual([origin], list(deps.ranked_urls(name)))
        with patch.dict(
            os.environ, {"MOBI_LINUX_REGION": "auto", "TZ": "Asia/Shanghai"}
        ):
            self.assertTrue(deps.domestic_build())

    def test_source_urls_are_distinct_and_always_include_the_original(self):
        with patch("dependencies._probe", return_value=False):
            for name, (origin, _) in deps.ARCHIVES.items():
                urls = list(deps.ranked_urls(name))
                self.assertEqual(len(urls), 2 if name == "proot" else 3)
                self.assertEqual(len(urls), len(set(urls)))
                self.assertEqual(origin, urls[-1])
                self.assertTrue(all(url.startswith("https://") for url in urls))
        self.assertIn("/gentoo/distfiles/f9/", deps.mirrors("talloc")[0])

    def test_rejects_mirror_redirects_to_cleartext_or_userinfo(self):
        for url in ("http://unsafe.test", "https://user@unsafe.test"):
            with self.assertRaises(OSError):
                deps._HttpsRedirect().redirect_request(
                    None, None, None, None, None, url
                )

    def archive(self, *extra):
        archive = self.dir / "rootfs.tar.gz"
        with tarfile.open(archive, "w:gz") as out:
            for path, data in [
                ("./bin", None),
                ("./bin/sh", "busybox"),
                ("./bin/busybox", b"payload"),
                *extra,
            ]:
                entry = tarfile.TarInfo(path)
                if isinstance(data, bytes):
                    entry.size = len(data)
                    entry.mode = 0o755 if path == "./bin/busybox" else 0o644
                    out.addfile(entry, io.BytesIO(data))
                elif isinstance(data, str):
                    entry.type = tarfile.SYMTYPE
                    entry.linkname = data
                    out.addfile(entry)
                else:
                    entry.type = tarfile.DIRTYPE
                    out.addfile(entry)
        return archive

    def test_image_is_deterministic_with_relative_links_last(self):
        src = self.archive(("./bin/alias", "/bin/sh"), ("./message", b"hello"))
        first = self.dir / "first"
        second = self.dir / "second"
        prepare.write_index(src, first)
        prepare.write_index(src, second)
        self.assertEqual(first.read_bytes(), second.read_bytes())
        rows = [line.split("\t") for line in first.read_text().splitlines()]
        self.assertEqual(
            [row[:2] for row in rows],
            [
                ["dir", "bin"],
                ["bin", "bin/busybox"],
                ["file", "message"],
                ["dir", "workspace"],
                ["link", "bin/sh"],
                ["link", "bin/alias"],
            ],
        )
        self.assertEqual(rows[-1][2], "sh")
        offset, length = map(int, rows[2][2:])
        self.assertEqual(
            gzip.decompress(src.read_bytes())[offset : offset + length], b"hello"
        )

    def test_refuses_ambiguous_or_out_of_tree_entries(self):
        for path, target in [
            ("./bin/busybox", b"duplicate"),
            ("../outside", b"test"),
            ("/outside", b"test"),
            ("./bin/escape", "../../outside"),
            ("./workspace", None),
            ("./line\nbreak", b"test"),
            ("./key\tvalue", b"test"),
        ]:
            with self.subTest(path=path), self.assertRaises(ValueError):
                prepare.write_index(self.archive((path, target)), self.dir / "image")

    def test_package_inventory_uses_exact_origin_and_commit(self):
        db = b"P:busybox-binsh\nV:1.2-r3\nL:GPL-2.0-only\no:busybox\nc:abc123\n\n"
        text = prepare.source_manifest(self.archive(("./lib/apk/db/installed", db)))
        self.assertIn("busybox-binsh 1.2-r3 (GPL-2.0-only)", text)
        self.assertIn("/abc123/main/busybox", text)
        for url, digest in prepare.ARCHIVES.values():
            self.assertIn(f"{digest}  {url}", text)


if __name__ == "__main__":
    unittest.main()
