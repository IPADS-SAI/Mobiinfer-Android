#!/usr/bin/env python3
"""Exercise CLI and service contracts using real executables.

The HTTP cases run in a private Linux network namespace. The default tests
need no models. Pass both VoxCPM2 paths to exercise synthesis and streaming.
"""
import argparse
import base64
import contextlib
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


BIN = None
ENV = None
WORK = None
TLS = False
WEIGHTS = None


def run(name, *args, env=None):
    result = subprocess.run([str(BIN / name), *args], cwd=WORK, env=env or ENV,
                            stdin=subprocess.DEVNULL, capture_output=True,
                            text=True, timeout=20)
    return result.returncode, result.stdout + result.stderr


@contextlib.contextmanager
def service(name="llama-omni-server", *options, plain=False):
    with socket.socket() as bound:
        bound.bind(("127.0.0.1", 0))
        port = bound.getsockname()[1]
    with tempfile.TemporaryFile() as log:
        command = [str(BIN / name), "--host", "127.0.0.1", "--port", str(port), "--offline", *options]
        if TLS and not plain:
            command += ["--ssl-key-file", str(Path(WORK) / "key.pem"),
                        "--ssl-cert-file", str(Path(WORK) / "cert.pem")]
        process = subprocess.Popen(command,
                                   cwd=WORK, env=ENV, stdin=subprocess.DEVNULL,
                                   stdout=log, stderr=log)
        try:
            for _ in range(2400 if options else 100):
                if process.poll() is not None:
                    log.seek(0)
                    raise RuntimeError(f"{name} exited {process.returncode}: " + log.read().decode(errors="replace"))
                try:
                    with socket.create_connection(("127.0.0.1", port), timeout=.1):
                        break
                except OSError:
                    time.sleep(.05)
            else:
                raise TimeoutError(f"{name} did not start")
            yield port
        finally:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)


def connect(port, plain, timeout):
    return (http.client.HTTPSConnection("127.0.0.1", port, timeout=timeout,
                                        context=ssl._create_unverified_context()) if TLS and not plain else
            http.client.HTTPConnection("127.0.0.1", port, timeout=timeout))


def request(port, path, body=None, *, plain=False, timeout=3):
    connection = connect(port, plain, timeout)
    try:
        data = None if body is None else json.dumps(body)
        connection.request("GET" if body is None else "POST", path, data,
                           {"Content-Type": "application/json"})
        response = connection.getresponse()
        return response.status, dict(response.getheaders()), response.read()
    finally:
        connection.close()


class CLI(unittest.TestCase):
    def test_help_and_alias(self):
        for name in ("llama-cli", "llama-omni-server", "llama-tts-server"):
            for option in ("-h", "--help"):
                with self.subTest(binary=name, option=option):
                    code, output = run(name, option)
                    self.assertEqual(code, 0, output)
                    self.assertIn("--model", output)
                    self.assertIn("--load-mode", output)

    def test_unknown_argument(self):
        for name in ("llama-cli", "llama-omni-server", "llama-tts-server"):
            with self.subTest(binary=name):
                code, output = run(name, "--b03-invalid-option")
                self.assertEqual(code, 1, output)
                self.assertIn("invalid argument", output)

    def test_missing_model_and_invalid_values(self):
        for args, message in (([], "--model is required"),
                              (["--load-mode", "invalid"], "invalid value"),
                              (["--moe-slot-bank", "0"], "moe-slot-bank must be positive"),
                              (["--moe-slot-bank", "-1"], "moe-slot-bank must be positive")):
            with self.subTest(arguments=args):
                code, output = run("llama-cli", *args)
                self.assertEqual(code, 1, output)
                self.assertIn(message, output)

    def test_load_modes_and_environment(self):
        model = str(Path(WORK) / "missing.gguf")
        for mode in ("auto", "none", "mmap", "mlock", "mmap+mlock", "dio"):
            with self.subTest(mode=mode):
                code, output = run("llama-cli", "-m", model, "--offline", "-ngl", "0", "-lm", mode)
                self.assertEqual(code, 1, output)
                self.assertIn("failed to load model", output)
                self.assertNotIn("error while handling argument", output)
        env = dict(ENV, LLAMA_ARG_LOAD_MODE="dio", LLAMA_ARG_MODEL=model)
        code, output = run("llama-cli", "--offline", "-ngl", "0", env=env)
        self.assertEqual(code, 1, output)
        self.assertIn("failed to load model", output)

    def test_tts_startup_requires_weights(self):
        code, output = run("llama-tts-server", "--offline")
        self.assertEqual(code, 1, output)
        self.assertIn("No VoxCPM2 models specified", output)
        code, output = run("llama-tts-server", "--offline", "--voxcpm2-base-lm",
                           str(Path(WORK) / "lm.gguf"), "--voxcpm2-acoustic",
                           str(Path(WORK) / "acoustic.gguf"))
        self.assertEqual(code, 1, output)
        self.assertIn("VoxCPM2 init failed", output)


class Omni(unittest.TestCase):
    def test_plain_http_and_listen_address(self):
        with service(plain=True) as port:
            self.assertEqual(request(port, "/health", plain=True)[0], 200)
            with socket.socket() as other:
                # The server must honor --host, leaving the other address free.
                other.bind(("127.0.0.2", port))

    def test_listen_failure(self):
        with socket.socket() as busy:
            busy.bind(("127.0.0.1", 0))
            busy.listen()
            code, output = run("llama-omni-server", "--offline", "--host", "127.0.0.1",
                               "--port", str(busy.getsockname()[1]))
            self.assertEqual(code, 1, output)
            self.assertIn("Failed to listen", output)

    def test_bad_tls_configuration(self):
        key = ["--ssl-key-file", "missing.key"]
        cert = ["--ssl-cert-file", "missing.crt"]
        for name in ("llama-omni-server", "llama-tts-server"):
            for options in (key, cert, key + cert):
                with self.subTest(name=name, options=options):
                    code, output = run(name, "--offline", *options)
                    self.assertEqual(code, 1, output)
                    self.assertIn("SSL", output)
                    self.assertNotIn("No VoxCPM2 models specified", output)

    def test_no_model_routes_and_recovery(self):
        with service() as port:
            for path in ("/health", "/v1/health"):
                status, headers, data = request(port, path)
                self.assertEqual(status, 200)
                self.assertTrue(headers["Content-Type"].startswith("application/json"))
                self.assertEqual(headers["X-Engine"], "comni")
                self.assertEqual(json.loads(data), {"status": "ok", "engine": "comni"})
            cases = [
                ("/v1/stream/omni_init", {}, 500, '"msg_type" or "media_type" must be provided'),
                ("/v1/stream/omni_init", {"media_type": 2}, 500, "LLM model path (-m) is required"),
                ("/v1/stream/prefill", {}, 500, '"audio_path_prefix" must be provided as string'),
                ("/v1/stream/prefill", {"audio_path_prefix": "", "cnt": "bad"}, 500,
                 '"cnt" must be provided as integer'),
                ("/v1/stream/prefill", {"audio_path_prefix": "", "cnt": 0}, 500, "omni context not initialized"),
                ("/v1/stream/decode", {}, 500, "omni context not initialized"),
                ("/v1/stream/update_session_config", {}, 500, "omni context not initialized"),
                ("/sessions/b03-nonexistent/close", {}, 404, "session not found"),
            ]
            for path, body, expected, message in cases:
                with self.subTest(path=path, body=body):
                    status, headers, data = request(port, path, body)
                    self.assertEqual(status, expected, data)
                    self.assertTrue(headers["Content-Type"].startswith("application/json"))
                    error = json.loads(data)["error"]
                    self.assertIn(message, error["message"])
                    self.assertEqual(error["type"], "not_found" if expected == 404 else "invalid_request_error")
                    self.assertEqual(request(port, "/health")[0], 200)

    def test_websocket_rejects_invalid_init_and_reconnects(self):
        with service() as port:
            for _ in range(2):
                raw = socket.create_connection(("127.0.0.1", port), timeout=3)
                with (ssl._create_unverified_context().wrap_socket(raw, server_hostname="localhost")
                      if TLS else raw) as connection:
                    key = base64.b64encode(os.urandom(16)).decode()
                    connection.sendall((f"GET /backend HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
                                        "Upgrade: websocket\r\nConnection: Upgrade\r\n"
                                        f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n").encode())
                    with connection.makefile("rb") as stream:
                        status = stream.readline(8192)
                        self.assertTrue(status.startswith(b"HTTP/1.1 101 "), status)
                        headers = http.client.parse_headers(stream)
                        expected = base64.b64encode(hashlib.sha1(
                            (key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode()).digest())
                        self.assertEqual(headers["Sec-WebSocket-Accept"], expected.decode())
                        mask = os.urandom(4)
                        payload = b"{}"
                        connection.sendall(bytes([0x81, 0x80 | len(payload)]) + mask +
                                           bytes(byte ^ mask[i % 4] for i, byte in enumerate(payload)))
                        reply = stream.read(2)
                        self.assertEqual(len(reply), 2, reply)
                        self.assertEqual(reply[0] & 0x0f, 8, reply)
            self.assertEqual(request(port, "/health")[0], 200)


class Speech(unittest.TestCase):
    def check_wav(self, data, rate, *, streaming=False):
        self.assertGreater(len(data), 44)
        fields = struct.unpack_from("<4sI4s4sIHHIIHH4sI", data)
        riff = 0x7fffffff if streaming else len(data) - 8
        size = 0x7fffffff if streaming else len(data) - 44
        self.assertEqual(fields, (b"RIFF", riff, b"WAVE", b"fmt ", 16, 1, 1,
                                  rate, 2 * rate, 2, 16, b"data", size))
        self.assertEqual(len(data) % 2, 0)
        self.assertTrue(any(data[44:]), "silent PCM16 samples")

    def test_speech(self):
        base, acoustic = WEIGHTS
        options = ("-t", "8", "--voxcpm2-base-lm", base, "--voxcpm2-acoustic", acoustic)
        if TLS:
            # A build with TLS support must also start without a certificate.
            with service("llama-tts-server", *options, plain=True) as port:
                self.assertEqual(request(port, "/health", plain=True)[0], 200)
        with service("llama-tts-server", *options) as port:
            def call(path, body=None, status=200, mime="application/json"):
                code, headers, data = request(port, path, body, timeout=120)
                self.assertEqual(code, status, data[:160])
                self.assertEqual(headers["Content-Type"].split(";")[0], mime)
                if path.endswith("/stream") and status == 200:
                    self.assertEqual(headers["Transfer-Encoding"], "chunked")
                return json.loads(data) if mime == "application/json" else data

            for path in ("/health", "/v1/health"):
                self.assertEqual(call(path), {"status": "ok", "engine": "voxcpm2"})

            speech = "/v1/audio/speech"
            stream = speech + "/stream"
            models = speech + "/models"
            init = "/v1/voxcpm2/init"
            model, = call(models)["data"]
            self.assertEqual(model["id"], "voxcpm")
            rate = model["sample_rate"]
            self.assertGreater(rate, 0)
            self.assertIn("error", call(init, {"base_lm": "absent.gguf", "acoustic": acoustic}, 500))
            loaded = call(init, {"base_lm": base, "acoustic": acoustic})
            self.assertTrue(loaded["success"])
            self.assertEqual(loaded["sample_rate"], rate)
            self.assertEqual(call(models)["data"], [model])

            args = {"input": "Hello.", "model": "voxcpm", "seed": 42,
                    "max_steps": 8, "inference_timesteps": 2}
            for path in (speech, stream):
                for invalid in ({}, dict(args, input=""), dict(args, model="unknown")):
                    self.assertIn("error", call(path, invalid, 500))
                for invalid in (dict(args, inference_timesteps=0),
                                dict(args, inference_timesteps=101),
                                dict(args, max_steps=0),
                                dict(args, max_steps=2001)):
                    self.assertIn("error", call(path, invalid, 400))
                self.assertEqual(call("/health")["status"], "ok")
            for invalid in (dict(args, response_format="ogg"), dict(args, reference_audio="YWJj")):
                self.assertIn("error", call(speech, invalid, 500))

            # Reuse generated speech as the reference so no recording is needed.
            wav = call(speech, args, mime="audio/wav")
            self.check_wav(wav, rate)
            ref = dict(args, input="Good morning.", reference_audio=base64.b64encode(wav).decode())
            for body in (ref, dict(ref, prompt_text=args["input"])):
                self.check_wav(call(speech, body, mime="audio/wav"), rate)

            pcm = call(speech, dict(args, response_format="pcm"), mime="audio/pcm")
            self.assertTrue(any(pcm))
            self.assertTrue(all(math.isfinite(x) for x, in struct.iter_unpack("=f", pcm)))
            self.check_wav(call(stream, args, mime="audio/wav"), rate, streaming=True)

            # Disconnect after the first audio samples, then reuse the same process.
            with contextlib.closing(connect(port, False, 120)) as conn:
                body = json.dumps(dict(args, input="A longer speech synthesis request.", max_steps=32))
                conn.request("POST", stream, body, {"Content-Type": "application/json"})
                with conn.getresponse() as response:
                    self.assertEqual(response.status, 200)
                    self.check_wav(response.read(44 + 2048), rate, streaming=True)
            self.check_wav(call(speech, args, mime="audio/wav"), rate)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin-dir", type=Path, required=True)
    parser.add_argument("--tls", action="store_true", help="Use TLS for builds with LLAMA_OPENSSL=ON (requires openssl)")
    parser.add_argument("--voxcpm2-base-lm", type=Path, help="Enable speech tests with both VoxCPM2 model files")
    parser.add_argument("--voxcpm2-acoustic", type=Path)
    parser.add_argument("--network-isolated", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    directory = args.bin_dir.resolve()
    for name in ("llama-cli", "llama-omni-server", "llama-tts-server"):
        if not (directory / name).is_file():
            parser.error(f"missing binary {directory / name}")
    global WEIGHTS
    if args.voxcpm2_base_lm or args.voxcpm2_acoustic:
        paths = (args.voxcpm2_base_lm, args.voxcpm2_acoustic)
        if not all(p and p.is_file() for p in paths):
            parser.error("supply both VoxCPM2 model files")
        WEIGHTS = tuple(str(p.resolve()) for p in paths)
    if not args.network_isolated:
        if not shutil.which("unshare"):
            print("SKIP: private network namespace requires Linux unshare", file=sys.stderr)
            return 77
        return subprocess.run(["unshare", "--user", "--map-root-user", "--net", sys.executable,
                               str(Path(__file__).resolve()), *sys.argv[1:], "--network-isolated"],
                              timeout=900 if WEIGHTS else 120).returncode
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as control:
        fcntl.ioctl(control, 0x8914, struct.pack("16sh", b"lo", 0x1 | 0x8 | 0x40))
    global BIN, ENV, WORK, TLS
    BIN = directory
    TLS = args.tls
    ENV = {key: value for key, value in os.environ.items()
           if not key.startswith(("LLAMA_ARG_", "LLAMA_MOE_"))}
    ENV["NO_COLOR"] = "1"
    with tempfile.TemporaryDirectory(prefix="mobiinfer-services-") as work:
        WORK = work
        if TLS:
            subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "1",
                            "-subj", "/CN=localhost", "-keyout", str(Path(work) / "key.pem"),
                            "-out", str(Path(work) / "cert.pem")], check=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=20)
        suite = unittest.TestSuite([unittest.defaultTestLoader.loadTestsFromTestCase(CLI),
                                  unittest.defaultTestLoader.loadTestsFromTestCase(Omni)])
        if WEIGHTS:
            suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(Speech))
        result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
