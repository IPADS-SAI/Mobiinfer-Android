#!/usr/bin/env python3
"""T0021 B03 C12: VoxCPM2 ordinary speech synthesis regression.

Standalone command (run from the repository root; pass the build's matching
library directory in LD_LIBRARY_PATH when the binary has no RUNPATH):

  LD_LIBRARY_PATH=/path/to/build/lib python3 -B \\
    tools/server/tests/runtime-services/test_voice_speech.py \\
    --bin-dir /path/to/build/bin \\
    --base-lm /path/to/VoxCPM2-BaseLM-Q8_0.gguf \\
    --acoustic /path/to/VoxCPM2-Acoustic-F16.gguf \\
    --server-log /path/to/evidence/server.log

The test uses only the Python standard library. It starts llama-tts-server on
an ephemeral loopback port with -t 4 and, when unshare is available, inside a
private user/network namespace containing only loopback. It exercises
POST /v1/voxcpm2/init, GET /v1/audio/speech/models and POST /v1/audio/speech
with real weights, comparing valid text against empty input and decoding the
returned WAV. No model or audio files are written. If the two weight paths are
not supplied, it exits 77 without sending model-backed requests.

This file intentionally leaves listener/TLS behavior, streaming, PCM,
reference audio and disconnect reuse to the existing service checks.
"""
import argparse
import contextlib
import http.client
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import unittest

from service_test_utils import enter_voice_namespace, find_free_port, wav_info


BIN_DIR = None
WEIGHTS = None
SERVER_LOG = None
STARTUP_TIMEOUT = 60.0
REQUEST_TIMEOUT = 120.0
NETNS_ENV = "VOICE_SPEECH_ISOLATED_NETNS"


@contextlib.contextmanager
def running_server():
    port = find_free_port()
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(("LLAMA_ARG_", "LLAMA_MOE_"))}
    env["NO_COLOR"] = "1"
    command = [
        str(BIN_DIR / "llama-tts-server"),
        "--host", "127.0.0.1",
        "--port", str(port),
        "--offline",
        "-t", "4",
        "--voxcpm2-base-lm", WEIGHTS[0],
        "--voxcpm2-acoustic", WEIGHTS[1],
    ]
    process = None
    with tempfile.TemporaryDirectory(prefix="voice-speech-") as work:
        log_path = Path(work) / "llama-tts-server.log"
        with open(log_path, "wb") as log_file:
            try:
                process = subprocess.Popen(
                    command, cwd=work, env=env, stdin=subprocess.DEVNULL,
                    stdout=log_file, stderr=subprocess.STDOUT,
                )
                deadline = time.monotonic() + STARTUP_TIMEOUT
                while time.monotonic() < deadline:
                    if process.poll() is not None:
                        log_file.flush()
                        output = log_path.read_text(encoding="utf-8", errors="replace")
                        raise RuntimeError(
                            f"llama-tts-server exited {process.returncode} before "
                            f"listening on 127.0.0.1:{port}:\n{output}"
                        )
                    try:
                        with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                            break
                    except OSError:
                        time.sleep(0.05)
                else:
                    raise TimeoutError(
                        f"llama-tts-server did not listen on 127.0.0.1:{port} "
                        f"within {STARTUP_TIMEOUT:.1f}s"
                    )
                yield port
            finally:
                if process is not None and process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait(timeout=5)
                log_file.flush()
                if SERVER_LOG is not None:
                    SERVER_LOG.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(log_path, SERVER_LOG)


def http_request(port, method, path, payload=None):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=REQUEST_TIMEOUT)
    try:
        headers = {}
        body = None
        if payload is not None:
            body = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        connection.request(method, path, body=body, headers=headers)
        response = connection.getresponse()
        raw = response.read()
        response_headers = {key.lower(): value for key, value in response.getheaders()}
        return response.status, response_headers, raw
    finally:
        connection.close()


def json_call(port, method, path, payload=None):
    status, headers, raw = http_request(port, method, path, payload)
    content_type = headers.get("content-type", "").split(";", 1)[0].strip().lower()
    try:
        body = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        body = None
    return status, content_type, body, raw


class VoiceSpeech(unittest.TestCase):
    def test_init_model_list_and_ordinary_speech(self):
        base_lm, acoustic = WEIGHTS
        with running_server() as port:
            init_payload = {"base_lm": base_lm, "acoustic": acoustic}
            status, content_type, body, raw = json_call(
                port, "POST", "/v1/voxcpm2/init", init_payload
            )
            self.assertEqual(status, 200, raw[:200])
            self.assertEqual(content_type, "application/json")
            self.assertIsInstance(body, dict)
            self.assertIs(body.get("success"), True, body)
            self.assertEqual(body.get("base_lm"), base_lm)
            self.assertEqual(body.get("acoustic"), acoustic)
            sample_rate = body.get("sample_rate")
            self.assertIsInstance(sample_rate, int)
            self.assertEqual(sample_rate, 48000)
            print(f"PASS init: status={status} success={body.get('success')} "
                  f"sample_rate={sample_rate}", flush=True)

            status, content_type, body, raw = json_call(
                port, "GET", "/v1/audio/speech/models"
            )
            self.assertEqual(status, 200, raw[:200])
            self.assertEqual(content_type, "application/json")
            self.assertIsInstance(body, dict)
            self.assertEqual(body.get("object"), "list")
            models = body.get("data")
            self.assertIsInstance(models, list)
            matches = [model for model in models if model.get("id") == "voxcpm"]
            self.assertEqual(len(matches), 1, body)
            model = matches[0]
            self.assertEqual(model.get("object"), "model")
            self.assertEqual(model.get("sample_rate"), sample_rate)
            self.assertGreater(model.get("feat_dim", 0), 0)
            self.assertGreater(model.get("patch_size", 0), 0)
            print(f"PASS models: id={model.get('id')} object={model.get('object')} "
                  f"sample_rate={model.get('sample_rate')} "
                  f"feat_dim={model.get('feat_dim')} "
                  f"patch_size={model.get('patch_size')}", flush=True)

            params = {
                "model": "voxcpm",
                "seed": 42,
                "max_steps": 8,
                "inference_timesteps": 2,
            }

            status, content_type, body, raw = json_call(
                port, "POST", "/v1/audio/speech", dict(params, input="")
            )
            self.assertEqual(status, 500, raw[:200])
            self.assertEqual(content_type, "application/json")
            self.assertIsInstance(body, dict)
            error = body.get("error")
            self.assertIsInstance(error, dict, body)
            self.assertEqual(error.get("type"), "invalid_request_error")
            self.assertIn('"input" is required', error.get("message", ""))
            print(f"PASS empty input: status={status} type={error.get('type')} "
                  f"message={error.get('message')!r}", flush=True)

            status, headers, data = http_request(
                port, "POST", "/v1/audio/speech",
                dict(params, input="MobiInfer voice synthesis check.",
                     response_format="wav"),
            )
            self.assertEqual(status, 200, data[:200])
            self.assertEqual(
                headers.get("content-type", "").split(";", 1)[0].strip().lower(),
                "audio/wav",
            )
            audio = wav_info(data, sample_rate)
            nframes, peak = audio["samples"], audio["peak_abs"]
            print(f"PASS speech: status={status} content_type=audio/wav "
                  f"bytes={len(data)} rate={sample_rate} frames={nframes} "
                  f"peak_pcm16={peak}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin-dir", type=Path, required=True,
                        help="directory containing llama-tts-server")
    parser.add_argument("--base-lm", type=Path,
                        help="VoxCPM2 BaseLM GGUF (required for model-backed test)")
    parser.add_argument("--acoustic", type=Path,
                        help="VoxCPM2 Acoustic GGUF (required for model-backed test)")
    parser.add_argument("--server-log", type=Path,
                        help="optional path to preserve the server stdout/stderr log")
    parser.add_argument("--startup-timeout", type=float, default=60.0)
    parser.add_argument("--request-timeout", type=float, default=120.0)
    parser.add_argument("--network-isolated", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    global BIN_DIR, WEIGHTS, SERVER_LOG, STARTUP_TIMEOUT, REQUEST_TIMEOUT
    BIN_DIR = args.bin_dir.resolve()
    if not (BIN_DIR / "llama-tts-server").is_file():
        parser.error(f"missing binary {BIN_DIR / 'llama-tts-server'}")
    if args.base_lm is None and args.acoustic is None:
        print("SKIP: --base-lm and --acoustic are required for model-backed "
              "VoxCPM2 speech synthesis; no request was sent", file=sys.stderr)
        return 77
    if args.base_lm is None or args.acoustic is None:
        parser.error("supply both --base-lm and --acoustic")
    paths = (args.base_lm.resolve(), args.acoustic.resolve())
    for path in paths:
        if not path.is_file():
            parser.error(f"missing VoxCPM2 weight {path}")
    WEIGHTS = (str(paths[0]), str(paths[1]))
    SERVER_LOG = args.server_log.resolve() if args.server_log else None
    STARTUP_TIMEOUT = args.startup_timeout
    REQUEST_TIMEOUT = args.request_timeout

    result = enter_voice_namespace(__file__, NETNS_ENV)
    if result is not None:
        return result

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(VoiceSpeech)
    run = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if run.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
