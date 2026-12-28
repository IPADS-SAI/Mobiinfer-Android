"""Verified Linux inputs. Mirror the original bytes, never a locally repacked rootfs."""

import concurrent.futures
import hashlib
import http.client
import os
import tempfile
import time
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

ALPINE = "3.25.1"
PROOT = "5.1.107.106"
TALLOC = "2.4.3"
DOMESTIC_HOSTS = ("https://mirrors.huaweicloud.com", "https://mirrors.aliyun.com")
PROOT_MIRROR = (
    "https://gitcode.com/YYDH2121/MobiInfer-Android/releases/download/"
    f"deps-proot-{PROOT}/proot-{PROOT}.zip"
)
ARCHIVES = {
    "alpine": (
        f"https://dl-cdn.alpinelinux.org/alpine/v3.25/releases/aarch64/alpine-minirootfs-{ALPINE}-aarch64.tar.gz",
        "ec3045bc27d4fdb0a6f4405f7f8a71058477832225c03f853f062e949d442964",
    ),
    "proot": (
        f"https://codeload.github.com/termux/proot/zip/refs/tags/v{PROOT}",
        "e2c0731f03a8b8812217dd51a08e3cb88586ce96d461d1fd2789050509403cda",
    ),
    "talloc": (
        f"https://www.samba.org/ftp/talloc/talloc-{TALLOC}.tar.gz",
        "dc46c40b9f46bb34dd97fe41f548b0e8b247b77a918576733c528e83abd854dd",
    ),
}
MAX_ARCHIVE_BYTES = 8 * 1024 * 1024


def mirrors(package):
    if package == "proot":
        return [PROOT_MIRROR, ARCHIVES[package][0]]
    if package == "talloc":
        # Gentoo distfiles use the first byte of BLAKE2b(filename) as a shard.
        name = f"talloc-{TALLOC}.tar.gz"
        shard = hashlib.blake2b(name.encode()).hexdigest()[:2]
        path = f"/gentoo/distfiles/{shard}/{name}"
    else:
        path = urlsplit(ARCHIVES[package][0]).path
    return [host + path for host in DOMESTIC_HOSTS]


class _HttpsRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, msg, headers, newurl):
        target = urlsplit(newurl)
        if (
            target.scheme != "https"
            or not target.hostname
            or target.username is not None
        ):
            raise OSError("Unsafe Linux dependency redirect")
        return super().redirect_request(request, fp, code, msg, headers, newurl)


def _open(url, method, timeout):
    request = urllib.request.Request(
        url, method=method, headers={"Accept-Encoding": "identity"}
    )
    return urllib.request.build_opener(_HttpsRedirect()).open(request, timeout=timeout)


def _probe(url):
    try:
        with _open(url, "HEAD", 3) as response:
            return response.status == 200
    except (OSError, ValueError, http.client.HTTPException):
        return False


def domestic_build():
    """Use the host time zone, with an explicit override for CI and remote builders."""
    region = os.getenv("MOBI_LINUX_REGION", "auto").lower()
    if region not in ("auto", "cn", "global"):
        raise ValueError("MOBI_LINUX_REGION must be auto, cn or global")
    if region != "auto":
        return region == "cn"
    zone = os.getenv("TZ", "").lstrip(":").lower()
    if not zone and Path("/etc/localtime").is_symlink():
        zone = str(Path("/etc/localtime").resolve()).split("zoneinfo/")[-1].lower()
        # A container may bind-mount the host's zone file over /usr/share/zoneinfo/Etc/UTC.
        if zone == "etc/utc" and time.timezone != 0:
            zone = ""
    if zone:
        return zone in {
            "asia/shanghai",
            "asia/chongqing",
            "asia/chungking",
            "asia/harbin",
            "asia/urumqi",
            "asia/kashgar",
            "prc",
            "cst-8",
        }
    return time.tzname[0] == "CST" and time.timezone == -8 * 3600


def ranked_urls(package):
    """Start the first GET once a mirror responds. HEAD failure need not mean GET failure."""
    origin = ARCHIVES[package][0]
    if not domestic_build():
        yield origin
        return
    urls = mirrors(package)
    fallback = [] if origin in urls else [origin]
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(urls)) as pool:
        pending = {pool.submit(_probe, url): url for url in urls}
        for probe in concurrent.futures.as_completed(pending):
            if probe.result():
                fastest = pending[probe]
                urls.remove(fastest)
                yield fastest
                break
    yield from urls
    yield from fallback


def _valid(path, digest):
    return (
        path.stat().st_size <= MAX_ARCHIVE_BYTES
        and hashlib.sha256(path.read_bytes()).hexdigest() == digest
    )


def fetch(package, cache, offline):
    url, digest = ARCHIVES[package]
    path = cache / digest
    if path.exists():
        if not _valid(path, digest):
            raise RuntimeError(
                f"Invalid cached {package} archive. Remove {path} and retry."
            )
        return path
    if offline:
        raise FileNotFoundError(f"Missing cached Linux shell dependency {url} ({path})")
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        partial = Path(tmp) / package
        errors = []
        for source in ranked_urls(package):
            try:
                with _open(source, "GET", 15) as stream:
                    if stream.status != 200:
                        raise OSError(f"Unexpected HTTP status {stream.status}")
                    partial.write_bytes(stream.read(MAX_ARCHIVE_BYTES + 1))
                if not _valid(partial, digest):
                    raise OSError("Checksum mismatch")
            except (OSError, ValueError, http.client.HTTPException) as exc:
                errors.append(f"{urlsplit(source).hostname}: {exc}")
                continue
            os.replace(partial, path)
            return path
        raise RuntimeError(f"Failed to fetch {package} ({', '.join(errors)})")
