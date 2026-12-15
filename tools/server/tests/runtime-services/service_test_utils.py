"""Loopback setup and wire-format checks shared by the model-backed service regressions."""
import array
import fcntl
import hashlib
import math
import os
import shutil
import socket
import struct
import subprocess
import sys


SIOCGIFFLAGS = 0x8913
SIOCSIFFLAGS = 0x8914
IFF_UP = 0x1


def bring_up_loopback() -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        ifr = struct.pack("16sH22x", b"lo", 0)
        flags = struct.unpack("16sH22x", fcntl.ioctl(sock.fileno(), SIOCGIFFLAGS, ifr))[1]
        fcntl.ioctl(sock.fileno(), SIOCSIFFLAGS, struct.pack("16sH22x", b"lo", flags | IFF_UP))


def enter_voice_namespace(script, marker):
    """Re-run a loopback-only speech test privately when Linux unshare is available."""
    if os.environ.get(marker) == "1":
        names = [name for _, name in socket.if_nameindex()]
        if names != ["lo"]:
            raise RuntimeError(f"expected only private loopback, found {names!r}")
        bring_up_loopback()
        return None
    unshare = shutil.which("unshare")
    if not unshare:
        # The server honors --host 127.0.0.1, so loopback-only binding is
        # still enforced without a private namespace.
        return None
    env = dict(os.environ)
    env[marker] = "1"
    completed = subprocess.run(
        [unshare, "--user", "--map-root-user", "--net",
         sys.executable, "-B", os.path.abspath(script), *sys.argv[1:]],
        env=env,
    )
    return completed.returncode


def find_free_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def health_ok(body, engine):
    return isinstance(body, dict) and body.get("status") == "ok" and body.get("engine") == engine


def pcm16_samples(payload):
    if not payload or len(payload) % 2:
        raise ValueError("empty or unaligned PCM16 payload")
    samples = array.array("h")
    samples.frombytes(payload)
    if sys.byteorder != "little":
        samples.byteswap()
    return samples


def wav_info(data, expected_rate):
    parsed = wav_stream_header(data)
    if parsed is None or parsed[1] != expected_rate:
        raise ValueError("missing WAV format/data or unexpected sample rate")
    if struct.unpack_from("<I", data, 4)[0] != len(data) - 8:
        raise ValueError("RIFF size does not match the response")
    offset, _ = parsed
    size = struct.unpack_from("<I", data, offset - 4)[0]
    if offset + size > len(data):
        raise ValueError("truncated WAV audio")
    samples = pcm16_samples(data[offset:offset + size])
    peak = max(abs(sample) for sample in samples)
    if not peak:
        raise ValueError("silent WAV audio")
    return dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest(),
                sample_rate=expected_rate, channels=1, bits=16, samples=len(samples),
                nonzero_samples=sum(sample != 0 for sample in samples), peak_abs=peak,
                rms=round(math.sqrt(sum(sample * sample for sample in samples) / len(samples)), 3),
                valid=True)


def wav_stream_header(data):
    """Return (header length, sample rate), or None while the header is incomplete."""
    if len(data) < 12:
        return None
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError("invalid streaming RIFF/WAVE header")
    offset = 12
    rate = None
    while offset + 8 <= len(data):
        kind, size = struct.unpack_from("<4sI", data, offset)
        start = offset + 8
        if kind == b"data":
            if rate is None:
                raise ValueError("WAV data chunk precedes format")
            return start, rate
        if start + size > len(data):
            return None
        if kind == b"fmt ":
            if size < 16:
                raise ValueError("short WAV format chunk")
            encoding, channels, rate, byte_rate, align, bits = struct.unpack_from("<HHIIHH", data, start)
            if (encoding, channels, align, bits) != (1, 1, 2, 16) or rate <= 0 or byte_rate != rate * 2:
                raise ValueError("expected mono PCM16 streaming format")
        offset = start + size + size % 2
    return None


def valid_stream_header(data, rate):
    try:
        return wav_stream_header(data) == (len(data), rate)
    except (ValueError, struct.error):
        return False
