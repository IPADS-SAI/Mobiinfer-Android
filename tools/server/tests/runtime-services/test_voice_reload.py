#!/usr/bin/env python3
r"""Regression coverage for VoxCPM2 speech recovery after a failed model reload.

Fixed sequence in one server process (no restart):
  1. synthesize speech with the startup-valid model pair;
  2. reject a malformed init (missing model paths) without losing the active
     runtime (fallback), then confirm the runtime is still listed;
  3. POST /v1/voxcpm2/init with an invalid acoustic model and expect 500;
  4. confirm speech fails cleanly while no runtime is loaded;
  5. reload the valid model pair through /v1/voxcpm2/init;
  6. synthesize speech again and validate the final WAV response.

Standalone command (run from the repository root; replace placeholders):
  python3 -B tools/server/tests/runtime-services/test_voice_reload.py \
      --bin-dir <build>/bin \
      --lib-dir <build>/lib \
      --voxcpm2-base-lm <VoxCPM2-BaseLM-Q8_0.gguf> \
      --voxcpm2-acoustic <VoxCPM2-Acoustic-F16.gguf> \
      [--invalid-model <wrong-model.gguf>] [--tls] [--log-file <server.log>]

Use --help for the full option list. The server listens on 127.0.0.1 only and
is started inside a private Linux user+network namespace via unshare. Builds
with OpenSSL enabled need --tls (temporary self-signed certificate); plain
builds omit --tls. Audio bytes are validated in memory and never saved.
Missing VoxCPM2 weight files make the runner print SKIP and exit 77 instead
of reporting a pass; all HTTP failures make it exit non-zero.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import shutil
import socket
import ssl
import struct
import subprocess
import sys
import tempfile
import time
import unittest

SIOCGIFFLAGS = 0x8913
SIOCSIFFLAGS = 0x8914
IFF_UP = 0x1

BIN_DIR = None
LIB_DIR = None
BASE_LM = None
ACOUSTIC = None
INVALID_MODEL = None
TLS = False
ENV = None
WORK_DIR = None


def require(cond: bool, message: str) -> None:
    if not cond:
        raise RuntimeError(message)


def bring_up_loopback() -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        ifr = struct.pack("16sH22x", b"lo", 0)
        result = fcntl.ioctl(sock.fileno(), SIOCGIFFLAGS, ifr)
        flags = struct.unpack("16sH22x", result)[1]
        ifr = struct.pack("16sH22x", b"lo", flags | IFF_UP)
        fcntl.ioctl(sock.fileno(), SIOCSIFFLAGS, ifr)


def free_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def http_request(port: int, method: str, path: str,
                 payload: dict | None = None, timeout: float = 180.0):
    if TLS:
        conn = http.client.HTTPSConnection(
            "127.0.0.1", port, timeout=timeout,
            context=ssl._create_unverified_context(),
        )
    else:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        body = None
        headers = {}
        if payload is not None:
            body = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        conn.request(method, path, body=body, headers=headers)
        response = conn.getresponse()
        raw = response.read()
        hdrs = {k.lower(): v for k, v in response.getheaders()}
        return response.status, hdrs, raw
    finally:
        conn.close()


def wait_healthy(proc: subprocess.Popen[bytes], port: int, timeout: float = 120.0) -> None:
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-tts-server exited early with code {proc.returncode}")
        try:
            status, _, raw = http_request(port, "GET", "/health", timeout=2.0)
            if status == 200 and json.loads(raw) == {"status": "ok", "engine": "voxcpm2"}:
                return
            last = (status, raw[:120])
        except Exception as exc:  # noqa: BLE001
            last = repr(exc)
        time.sleep(0.2)
    raise TimeoutError(f"llama-tts-server did not become healthy in {timeout}s: {last}")


def process_snapshot(pid: int) -> dict:
    snapshot = {"pid": pid, "alive": True}
    try:
        status = Path(f"/proc/{pid}/status").read_text(encoding="utf-8", errors="replace")
        for key in ("VmRSS", "Threads", "VmSize"):
            for line in status.splitlines():
                if line.startswith(key + ":"):
                    snapshot[key] = line.split(":", 1)[1].strip()
        snapshot["open_fds"] = len(os.listdir(f"/proc/{pid}/fd"))
    except OSError as exc:
        snapshot["alive"] = False
        snapshot["error"] = str(exc)
    return snapshot


def parse_wav(data: bytes, expected_rate: int) -> dict:
    require(len(data) > 44, f"WAV response too short: {len(data)} bytes")
    fields = struct.unpack_from("<4sI4s4sIHHIIHH4sI", data, 0)
    (riff, riff_size, wave, fmt, fmt_size, audio_format, channels,
     sample_rate, byte_rate, block_align, bits, data_id, data_size) = fields
    require(riff == b"RIFF" and wave == b"WAVE" and fmt == b"fmt ",
            f"bad RIFF/WAVE header: {fields!r}")
    require(fmt_size == 16 and audio_format == 1 and channels == 1 and bits == 16,
            f"unexpected PCM format: {fields!r}")
    require(data_id == b"data" and data_size == len(data) - 44 and data_size > 0,
            f"inconsistent data chunk: len={len(data)} fields={fields!r}")
    require(sample_rate == expected_rate and byte_rate == sample_rate * 2 and block_align == 2,
            f"unexpected rate/layout: fields={fields!r} expected_rate={expected_rate}")
    require(riff_size == len(data) - 8, f"bad RIFF size: {riff_size} vs {len(data) - 8}")
    payload = data[44:]
    require(len(payload) % 2 == 0, f"odd PCM16 payload size {len(payload)}")
    samples = struct.unpack(f"<{len(payload) // 2}h", payload)
    require(bool(samples), "WAV contains no samples")
    nonzero = sum(1 for sample in samples if sample != 0)
    peak = max(abs(sample) for sample in samples)
    require(nonzero > 0 and peak > 0, "WAV is silent")
    rms = math.sqrt(sum(sample * sample for sample in samples) / len(samples))
    return {
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "sample_rate": sample_rate,
        "channels": channels,
        "bits": bits,
        "samples": len(samples),
        "nonzero_samples": nonzero,
        "peak_abs": peak,
        "rms": round(rms, 3),
        "valid": True,
    }


def start_server(port: int, log_path: Path):
    command = [
        str(BIN_DIR / "llama-tts-server"),
        "--offline",
        "--host", "127.0.0.1",
        "--port", str(port),
        "-t", "4",
        "--voxcpm2-base-lm", str(BASE_LM),
        "--voxcpm2-acoustic", str(ACOUSTIC),
    ]
    if TLS:
        key = WORK_DIR / "key.pem"
        cert = WORK_DIR / "cert.pem"
        subprocess.run(
            ["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes",
             "-days", "1", "-subj", "/CN=localhost",
             "-keyout", str(key), "-out", str(cert)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30,
        )
        command += ["--ssl-key-file", str(key), "--ssl-cert-file", str(cert)]
    log_fp = open(log_path, "wb")
    proc = subprocess.Popen(
        command, cwd=WORK_DIR, env=ENV, stdin=subprocess.DEVNULL,
        stdout=log_fp, stderr=subprocess.STDOUT,
    )
    return proc, log_fp


def stop_server(proc: subprocess.Popen[bytes] | None, log_fp) -> None:
    try:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
    finally:
        log_fp.close()


class VoiceReload(unittest.TestCase):
    def test_reload_failure_then_regenerate_in_same_process(self):
        port = free_port()
        log_path = Path(os.environ["T0023_VOICE_RELOAD_LOG"])
        proc, log_fp = start_server(port, log_path)
        try:
            wait_healthy(proc, port)
            pid = proc.pid
            starttime = Path(f"/proc/{pid}/stat").read_text().split()[21]
            snapshots = {"startup": process_snapshot(pid)}

            status, _, raw = http_request(port, "GET", "/v1/audio/speech/models")
            self.assertEqual(status, 200, raw[:200])
            models = json.loads(raw).get("data")
            self.assertTrue(isinstance(models, list) and models, raw[:200])
            rate = models[0]["sample_rate"]
            self.assertGreater(rate, 0)

            speech_args = {
                "input": "Hello.",
                "model": "voxcpm",
                "seed": 42,
                "max_steps": 8,
                "inference_timesteps": 2,
                "temperature": 0.0,
            }

            # Response 1: successful synthesis from the startup-valid models.
            status, headers, raw = http_request(
                port, "POST", "/v1/audio/speech", speech_args)
            self.assertEqual(status, 200, raw[:200])
            self.assertEqual(headers.get("content-type", "").split(";")[0], "audio/wav")
            initial_audio = parse_wav(raw, rate)
            snapshots["after_initial_speech"] = process_snapshot(pid)
            print(f"RESPONSE[1] POST /v1/audio/speech status={status} "
                  f"content_type={headers.get('content-type')} wav={json.dumps(initial_audio)}")

            # Response 2 (fallback): a malformed init is rejected before the
            # active runtime is touched, so the startup model stays usable.
            status, headers, raw = http_request(
                port, "POST", "/v1/voxcpm2/init", {})
            malformed_body = raw.decode("utf-8", errors="replace")
            print(f"RESPONSE[2] POST /v1/voxcpm2/init (malformed) status={status} "
                  f"content_type={headers.get('content-type')} body={malformed_body}")
            self.assertEqual(status, 500, malformed_body[:200])
            self.assertEqual(headers.get("content-type", "").split(";")[0], "application/json")
            malformed_json = json.loads(raw)
            self.assertIn("error", malformed_json)
            self.assertEqual(malformed_json["error"].get("type"), "invalid_request_error")
            self.assertIn('"base_lm" and "acoustic" are required',
                          malformed_json["error"].get("message", ""))
            self.assertIsNone(proc.poll(), "server exited after malformed init")
            status, _, raw = http_request(port, "GET", "/v1/audio/speech/models")
            self.assertEqual(status, 200, raw[:200])
            self.assertTrue(json.loads(raw).get("data"), "malformed init dropped active runtime")
            snapshots["after_malformed_init"] = process_snapshot(pid)

            # Response 3: invalid reload must fail with 500 and keep the process alive.
            invalid_payload = {
                "base_lm": str(BASE_LM),
                "acoustic": str(INVALID_MODEL),
            }
            status, headers, raw = http_request(
                port, "POST", "/v1/voxcpm2/init", invalid_payload)
            invalid_body = raw.decode("utf-8", errors="replace")
            print(f"RESPONSE[3] POST /v1/voxcpm2/init (invalid) status={status} "
                  f"content_type={headers.get('content-type')} body={invalid_body}")
            self.assertEqual(status, 500, invalid_body[:200])
            self.assertEqual(headers.get("content-type", "").split(";")[0], "application/json")
            invalid_json = json.loads(raw)
            self.assertIn("error", invalid_json)
            self.assertEqual(invalid_json["error"].get("type"), "server_error")
            self.assertIn("VoxCPM2 init failed", invalid_json["error"].get("message", ""))
            self.assertIsNone(proc.poll(), "server exited after failed reload")
            snapshots["after_failed_reload"] = process_snapshot(pid)
            self.assertEqual(snapshots["after_failed_reload"]["alive"], True)
            health_status, _, health_raw = http_request(port, "GET", "/health")
            self.assertEqual(health_status, 200, health_raw[:200])

            # Response 4 (negative): after the failed replace there is no live
            # runtime, so synthesis must fail cleanly without using stale state.
            status, headers, raw = http_request(
                port, "POST", "/v1/audio/speech", speech_args)
            uninit_body = raw.decode("utf-8", errors="replace")
            print(f"RESPONSE[4] POST /v1/audio/speech (uninitialized) status={status} "
                  f"content_type={headers.get('content-type')} body={uninit_body}")
            self.assertEqual(status, 500, uninit_body[:200])
            self.assertEqual(headers.get("content-type", "").split(";")[0], "application/json")
            uninit_json = json.loads(raw)
            self.assertIn("error", uninit_json)
            self.assertEqual(uninit_json["error"].get("type"), "invalid_request_error")
            self.assertIn("VoxCPM2 not initialized",
                          uninit_json["error"].get("message", ""))
            self.assertIsNone(proc.poll(), "server exited during uninitialized speech")

            # Response 5: valid reload of both supplied models.
            valid_payload = {
                "base_lm": str(BASE_LM),
                "acoustic": str(ACOUSTIC),
            }
            status, headers, raw = http_request(
                port, "POST", "/v1/voxcpm2/init", valid_payload)
            valid_body = raw.decode("utf-8", errors="replace")
            print(f"RESPONSE[5] POST /v1/voxcpm2/init (valid) status={status} "
                  f"content_type={headers.get('content-type')} body={valid_body}")
            self.assertEqual(status, 200, valid_body[:200])
            self.assertEqual(headers.get("content-type", "").split(";")[0], "application/json")
            valid_json = json.loads(raw)
            self.assertIs(valid_json.get("success"), True)
            self.assertEqual(valid_json.get("sample_rate"), rate)
            snapshots["after_valid_reload"] = process_snapshot(pid)

            # Response 6: synthesis succeeds again in the same process.
            status, headers, raw = http_request(
                port, "POST", "/v1/audio/speech", speech_args)
            self.assertEqual(status, 200, raw[:200])
            self.assertEqual(headers.get("content-type", "").split(";")[0], "audio/wav")
            final_audio = parse_wav(raw, rate)
            snapshots["after_final_speech"] = process_snapshot(pid)
            print(f"RESPONSE[6] POST /v1/audio/speech status={status} "
                  f"content_type={headers.get('content-type')} wav={json.dumps(final_audio)}")

            self.assertIsNone(proc.poll(), "server exited before final checks")
            self.assertEqual(Path(f"/proc/{pid}/stat").read_text().split()[21], starttime,
                             "server process was restarted")
            self.assertIsNotNone(process_snapshot(pid).get("VmRSS"))
            health_status, _, health_raw = http_request(port, "GET", "/health")
            self.assertEqual(health_status, 200, health_raw[:200])
            print(f"PROCESS pid={pid} starttime={starttime} snapshots={json.dumps(snapshots)}")
        finally:
            stop_server(proc, log_fp)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bin-dir", type=Path, required=True,
                        help="directory containing llama-tts-server")
    parser.add_argument("--lib-dir", type=Path,
                        help="runtime library directory for this build (sets LD_LIBRARY_PATH)")
    parser.add_argument("--voxcpm2-base-lm", type=Path,
                        help="valid VoxCPM2 BaseLM GGUF (absent/missing => exit 77 SKIP)")
    parser.add_argument("--voxcpm2-acoustic", type=Path,
                        help="valid VoxCPM2 Acoustic GGUF (absent/missing => exit 77 SKIP)")
    parser.add_argument("--invalid-model", type=Path,
                        help="wrong/invalid model file used to fail /v1/voxcpm2/init "
                             "(default: temporary corrupt file)")
    parser.add_argument("--tls", action="store_true",
                        help="use a temporary self-signed TLS certificate (OpenSSL builds)")
    parser.add_argument("--log-file", type=Path,
                        help="optional path to keep the llama-tts-server log")
    parser.add_argument("--network-isolated", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    bin_dir = args.bin_dir.resolve()
    server_bin = bin_dir / "llama-tts-server"
    if not server_bin.is_file():
        parser.error(f"missing required file: {server_bin}")
    missing_weights = []
    for option, value in (("--voxcpm2-base-lm", args.voxcpm2_base_lm),
                          ("--voxcpm2-acoustic", args.voxcpm2_acoustic)):
        if value is None:
            missing_weights.append(f"{option} (not supplied)")
        elif not value.is_file():
            missing_weights.append(f"{option} ({value})")
    if missing_weights:
        print("SKIP: missing VoxCPM2 weights: " + ", ".join(missing_weights), file=sys.stderr)
        return 77
    base_lm = args.voxcpm2_base_lm.resolve()
    acoustic = args.voxcpm2_acoustic.resolve()
    if args.lib_dir is not None and not args.lib_dir.resolve().is_dir():
        parser.error(f"missing library directory: {args.lib_dir}")
    if args.invalid_model is not None and not args.invalid_model.resolve().is_file():
        parser.error(f"missing invalid model file: {args.invalid_model}")

    if not args.network_isolated:
        if not shutil.which("unshare"):
            print("SKIP: private network namespace requires Linux unshare", file=sys.stderr)
            return 77
        return subprocess.run(
            ["unshare", "--user", "--map-root-user", "--net",
             sys.executable, str(Path(__file__).resolve()), *sys.argv[1:],
             "--network-isolated"],
            timeout=900,
        ).returncode

    names = [name for _, name in socket.if_nameindex()]
    require(names == ["lo"], f"expected only private loopback, got {names!r}")
    bring_up_loopback()

    global BIN_DIR, LIB_DIR, BASE_LM, ACOUSTIC, INVALID_MODEL, TLS, ENV, WORK_DIR
    BIN_DIR = bin_dir
    LIB_DIR = args.lib_dir.resolve() if args.lib_dir else None
    BASE_LM = base_lm
    ACOUSTIC = acoustic
    TLS = args.tls
    ENV = {key: value for key, value in os.environ.items()
           if not key.startswith(("LLAMA_ARG_", "LLAMA_MOE_"))}
    ENV["NO_COLOR"] = "1"
    ENV["PYTHONDONTWRITEBYTECODE"] = "1"
    if LIB_DIR is not None:
        ENV["LD_LIBRARY_PATH"] = str(LIB_DIR)
    with tempfile.TemporaryDirectory(prefix="mobiinfer-voice-reload-") as work:
        WORK_DIR = Path(work)
        if args.invalid_model is None:
            INVALID_MODEL = WORK_DIR / "invalid-model.gguf"
            INVALID_MODEL.write_bytes(b"not a valid GGUF model\n" * 8)
        else:
            INVALID_MODEL = args.invalid_model.resolve()
        if args.log_file is not None:
            log_path = args.log_file.resolve()
            log_path.parent.mkdir(parents=True, exist_ok=True)
        else:
            log_path = WORK_DIR / "llama-tts-server.log"
        os.environ["T0023_VOICE_RELOAD_LOG"] = str(log_path)
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(VoiceReload)
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        if result.wasSuccessful() and not args.log_file:
            pass
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
