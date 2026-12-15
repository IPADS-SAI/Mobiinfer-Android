#!/usr/bin/env python3
"""T0022 B03 C12/C17: VoxCPM2 audio stream disconnect + immediate reuse.

Standalone run from the repository root (add the build's matching library
directory to LD_LIBRARY_PATH when the binary has no RUNPATH):

  LD_LIBRARY_PATH=/path/to/build/lib python3 -B \\
    tools/server/tests/runtime-services/test_voice_disconnect.py \\
    --bin-dir /path/to/build/bin \\
    --base-lm /path/to/VoxCPM2-BaseLM-Q8_0.gguf \\
    --acoustic /path/to/VoxCPM2-Acoustic-F16.gguf \\
    --server-log /path/to/evidence/server.log

Add --tls for builds compiled with OpenSSL/httplib TLS; a temporary self-signed
certificate is generated with the local openssl executable. Plain builds omit
--tls. The test uses only the Python standard library, starts one private
llama-tts-server on an ephemeral loopback port with -t 4 (inside a private
user/network namespace when unshare is available), sends a real streaming
synthesis request, closes the connection immediately after the first audio
chunk, and immediately retries the same streaming route. It records the first
chunk, retry status, retry audio length and stream termination event, and fails
explicitly on timeout, empty/silent audio, premature EOF, or a stuck server.
It first checks negative stream requests (empty input, unknown model) return
JSON errors without wedging the server. Missing weight arguments exit 77
without sending model-backed requests.
"""
import argparse
import array
import fcntl
import json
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


BIN_DIR = None
WEIGHTS = None
TLS = False
SERVER_LOG = None
STARTUP_TIMEOUT = 60.0
REQUEST_TIMEOUT = 120.0
RETRY_TIMEOUT = 60.0
NETNS_ENV = "VOICE_DISCONNECT_ISOLATED_NETNS"
STREAM_TERMINAL = "chunked_zero_chunk+CRLF"
FIRST_DISCONNECT_TERMINAL = "client_disconnect_after_first_audio_chunk"


def bring_up_loopback():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        ifr = struct.pack("16sH22x", b"lo", 0)
        flags = struct.unpack("16sH22x", fcntl.ioctl(sock.fileno(), 0x8913, ifr))[1]
        fcntl.ioctl(sock.fileno(), 0x8914, struct.pack("16sH22x", b"lo", flags | 1))


def enter_network_namespace():
    if os.environ.get(NETNS_ENV) == "1":
        names = [name for _, name in socket.if_nameindex()]
        if names != ["lo"]:
            raise RuntimeError(f"expected only private loopback, found {names!r}")
        bring_up_loopback()
        return None
    unshare = shutil.which("unshare")
    if not unshare:
        # llama-tts-server honors --host 127.0.0.1, so loopback-only binding
        # is still enforced when unshare is unavailable.
        return None
    env = dict(os.environ)
    env[NETNS_ENV] = "1"
    completed = subprocess.run(
        [unshare, "--user", "--map-root-user", "--net",
         sys.executable, "-B", str(Path(__file__).resolve()), *sys.argv[1:]],
        env=env,
    )
    return completed.returncode


def free_loopback_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class SocketReader:
    def __init__(self, sock, deadline):
        self.sock = sock
        self.deadline = deadline
        self.buf = bytearray()

    def _recv(self):
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("deadline exceeded")
        self.sock.settimeout(remaining)
        try:
            data = self.sock.recv(8192)
        except socket.timeout as exc:
            raise TimeoutError("socket read timed out") from exc
        if not data:
            raise EOFError("peer closed connection")
        self.buf.extend(data)

    def read_until(self, marker):
        while marker not in self.buf:
            self._recv()
        end = self.buf.index(marker) + len(marker)
        out = bytes(self.buf[:end])
        del self.buf[:end]
        return out

    def read_exact(self, count):
        while len(self.buf) < count:
            self._recv()
        out = bytes(self.buf[:count])
        del self.buf[:count]
        return out

    def read_line(self):
        return self.read_until(b"\r\n")[:-2]

    def read_chunk(self):
        line = self.read_line()
        try:
            size = int(line.split(b";", 1)[0].strip(), 16)
        except ValueError as exc:
            raise ValueError(f"invalid chunk size line {line!r}") from exc
        if size == 0:
            while True:
                trailer = self.read_line()
                if trailer == b"":
                    break
            return None
        payload = self.read_exact(size)
        crlf = self.read_exact(2)
        if crlf != b"\r\n":
            raise ValueError(f"missing chunk CRLF after payload: {crlf!r}")
        return payload


def parse_headers(raw_head):
    text = raw_head.decode("iso-8859-1")
    lines = text.split("\r\n")
    status_line = lines[0] if lines else ""
    parts = status_line.split(" ", 2)
    if len(parts) < 2 or not parts[1].isdigit():
        raise ValueError(f"invalid HTTP status line {status_line!r}")
    status = int(parts[1])
    headers = {}
    for line in lines[1:]:
        if ":" in line:
            key, value = line.split(":", 1)
            headers[key.strip().lower()] = value.strip()
    return status, status_line, headers


def open_http_socket(port, deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("deadline exceeded before connect")
    raw = socket.create_connection(("127.0.0.1", port), timeout=remaining)
    try:
        if TLS:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("deadline exceeded before TLS handshake")
            raw.settimeout(remaining)
            return ssl._create_unverified_context().wrap_socket(
                raw, server_hostname="localhost")
        return raw
    except Exception:
        raw.close()
        raise


def send_request(sock, port, method, path, payload, deadline):
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    head = [f"{method} {path} HTTP/1.1", f"Host: 127.0.0.1:{port}",
            "Connection: close"]
    if body is not None:
        head.append("Content-Type: application/json")
        head.append(f"Content-Length: {len(body)}")
    data = ("\r\n".join(head) + "\r\n\r\n").encode("ascii")
    if body is not None:
        data += body
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("deadline exceeded before send")
    sock.settimeout(remaining)
    sock.sendall(data)


def read_body_from_headers(reader, headers):
    encoding = headers.get("transfer-encoding", "").lower()
    if "chunked" in encoding:
        chunks = bytearray()
        while True:
            chunk = reader.read_chunk()
            if chunk is None:
                return bytes(chunks)
            chunks.extend(chunk)
    if "content-length" in headers:
        length = int(headers["content-length"])
        return reader.read_exact(length)
    chunks = bytearray()
    while True:
        try:
            chunks.extend(reader.read_exact(1))
        except EOFError:
            return bytes(chunks)


def http_json(port, method, path, payload=None, timeout=30.0):
    deadline = time.monotonic() + timeout
    sock = open_http_socket(port, deadline)
    try:
        send_request(sock, port, method, path, payload, deadline)
        reader = SocketReader(sock, deadline)
        raw_head = reader.read_until(b"\r\n\r\n")
        status, _line, headers = parse_headers(raw_head)
        body = read_body_from_headers(reader, headers)
        return status, headers, body
    finally:
        sock.close()


def streaming_wav_header(rate):
    return struct.pack("<4sI4s4sIHHIIHH4sI",
                       b"RIFF", 0x7FFFFFFF, b"WAVE", b"fmt ", 16, 1, 1,
                       rate, rate * 2, 2, 16, b"data", 0x7FFFFFFF)


def pcm16_peak(audio):
    if len(audio) < 2 or len(audio) % 2:
        return 0
    samples = array.array("h")
    samples.frombytes(audio)
    if sys.byteorder != "little":
        samples.byteswap()
    return max((abs(sample) for sample in samples), default=0)


def consume_stream(reader, status, headers, started, stop_after_first_audio):
    outcome = {
        "status": status,
        "headers": headers,
        "header": bytearray(),
        "audio": bytearray(),
        "chunk_count": 0,
        "audio_chunk_count": 0,
        "first_audio_time_s": None,
        "first_audio_chunk_bytes": 0,
        "error_body": b"",
        "termination": "incomplete",
        "elapsed_s": 0.0,
    }
    if status != 200:
        phase = "error_body"
        try:
            outcome["error_body"] = read_body_from_headers(reader, headers)
            outcome["termination"] = f"http_error_status_{status}"
        except TimeoutError:
            outcome["termination"] = f"timeout_in_{phase}"
        except (EOFError, OSError, ValueError) as exc:
            outcome["termination"] = f"error_in_{phase}:{type(exc).__name__}:{exc}"
        outcome["elapsed_s"] = time.monotonic() - started
        return outcome
    if "chunked" not in headers.get("transfer-encoding", "").lower():
        outcome["termination"] = "missing_chunked_transfer_encoding"
        outcome["elapsed_s"] = time.monotonic() - started
        return outcome
    while True:
        phase = "chunk_header"
        try:
            line = reader.read_line()
        except TimeoutError:
            outcome["termination"] = "timeout_in_chunk_header"
            break
        except EOFError:
            outcome["termination"] = "premature_eof_before_chunk_header"
            break
        except (OSError, ssl.SSLError) as exc:
            outcome["termination"] = f"error_in_chunk_header:{type(exc).__name__}:{exc}"
            break
        try:
            size = int(line.split(b";", 1)[0].strip(), 16)
        except ValueError:
            outcome["termination"] = f"invalid_chunk_size_line:{line[:40]!r}"
            break
        if size == 0:
            phase = "terminal_trailer"
            try:
                while True:
                    trailer = reader.read_line()
                    if trailer == b"":
                        break
                outcome["termination"] = STREAM_TERMINAL
            except TimeoutError:
                outcome["termination"] = "timeout_in_terminal_trailer"
            except EOFError:
                outcome["termination"] = "premature_eof_in_terminal_trailer"
            except (OSError, ssl.SSLError) as exc:
                outcome["termination"] = f"error_in_terminal_trailer:{type(exc).__name__}:{exc}"
            break
        phase = "chunk_data"
        try:
            payload = reader.read_exact(size)
            crlf = reader.read_exact(2)
        except TimeoutError:
            outcome["termination"] = "timeout_in_chunk_data"
            break
        except EOFError:
            outcome["termination"] = "premature_eof_in_chunk_data"
            break
        except (OSError, ssl.SSLError) as exc:
            outcome["termination"] = f"error_in_chunk_data:{type(exc).__name__}:{exc}"
            break
        if crlf != b"\r\n":
            outcome["termination"] = f"invalid_chunk_crlf:{crlf!r}"
            break
        outcome["chunk_count"] += 1
        header_bytes = outcome["header"]
        if len(header_bytes) < 44:
            need = 44 - len(header_bytes)
            header_bytes.extend(payload[:need])
            payload = payload[need:]
        if payload:
            if outcome["first_audio_chunk_bytes"] == 0:
                outcome["first_audio_time_s"] = time.monotonic() - started
                outcome["first_audio_chunk_bytes"] = len(payload)
            outcome["audio_chunk_count"] += 1
            outcome["audio"].extend(payload)
        if stop_after_first_audio and outcome["first_audio_chunk_bytes"] > 0:
            outcome["termination"] = FIRST_DISCONNECT_TERMINAL
            break
    outcome["elapsed_s"] = time.monotonic() - started
    return outcome


def perform_stream(port, path, payload, timeout, stop_after_first_audio):
    started = time.monotonic()
    deadline = started + timeout
    outcome = {
        "status": None,
        "headers": {},
        "header": bytearray(),
        "audio": bytearray(),
        "chunk_count": 0,
        "audio_chunk_count": 0,
        "first_audio_time_s": None,
        "first_audio_chunk_bytes": 0,
        "error_body": b"",
        "termination": "not_started",
        "elapsed_s": 0.0,
    }
    phase = "connect"
    sock = None
    try:
        sock = open_http_socket(port, deadline)
        phase = "send_request"
        send_request(sock, port, "POST", path, payload, deadline)
        phase = "response_headers"
        reader = SocketReader(sock, deadline)
        raw_head = reader.read_until(b"\r\n\r\n")
        status, _line, headers = parse_headers(raw_head)
        outcome.update(consume_stream(reader, status, headers, started,
                                      stop_after_first_audio))
    except TimeoutError:
        outcome["termination"] = f"timeout_in_{phase}"
    except (OSError, EOFError, ValueError, ssl.SSLError) as exc:
        outcome["termination"] = f"error_in_{phase}:{type(exc).__name__}:{exc}"
    finally:
        if sock is not None:
            sock.close()
        outcome["elapsed_s"] = time.monotonic() - started
    return outcome


class ServerProcess:
    def __init__(self, bin_dir, weights, tls, server_log, startup_timeout):
        self.bin_dir = bin_dir
        self.weights = weights
        self.tls = tls
        self.server_log = server_log
        self.startup_timeout = startup_timeout
        self.port = None
        self.process = None
        self.work_dir = None
        self.log_path = None
        self.log_file = None
        self.log_text = ""
        self.stopped = False

    def start(self):
        self.port = free_loopback_port()
        self.work_dir = tempfile.TemporaryDirectory(prefix="voice-disconnect-")
        work = Path(self.work_dir.name)
        command = [
            str(self.bin_dir / "llama-tts-server"),
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "--offline",
            "-t", "4",
            "--voxcpm2-base-lm", self.weights[0],
            "--voxcpm2-acoustic", self.weights[1],
        ]
        if self.tls:
            openssl = shutil.which("openssl")
            if not openssl:
                raise RuntimeError("--tls requires the local openssl executable")
            key = work / "key.pem"
            cert = work / "cert.pem"
            subprocess.run(
                [openssl, "req", "-x509", "-newkey", "rsa:2048", "-nodes",
                 "-days", "1", "-subj", "/CN=localhost",
                 "-keyout", str(key), "-out", str(cert)],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                timeout=30,
            )
            command += ["--ssl-key-file", str(key), "--ssl-cert-file", str(cert)]
        env = {key: value for key, value in os.environ.items()
               if not key.startswith(("LLAMA_ARG_", "LLAMA_MOE_"))}
        env["NO_COLOR"] = "1"
        self.log_path = work / "llama-tts-server.log"
        self.log_file = open(self.log_path, "wb")
        self.process = subprocess.Popen(
            command, cwd=work, env=env, stdin=subprocess.DEVNULL,
            stdout=self.log_file, stderr=subprocess.STDOUT,
        )
        deadline = time.monotonic() + self.startup_timeout
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                self._flush_log()
                raise RuntimeError(
                    f"llama-tts-server exited {self.process.returncode} before "
                    f"listening on 127.0.0.1:{self.port}:\n{self.log_text}")
            try:
                with socket.create_connection(("127.0.0.1", self.port), timeout=0.2):
                    return
            except OSError:
                time.sleep(0.05)
        self._flush_log()
        raise TimeoutError(
            f"llama-tts-server did not listen on 127.0.0.1:{self.port} within "
            f"{self.startup_timeout:.1f}s:\n{self.log_text}")

    def _flush_log(self):
        if self.log_file is not None and not self.log_file.closed:
            self.log_file.flush()
        if self.log_path is not None and self.log_path.exists():
            self.log_text = self.log_path.read_text(encoding="utf-8", errors="replace")

    def stop(self):
        if self.stopped:
            return self.process.returncode if self.process is not None else None
        self.stopped = True
        return_code = None
        if self.process is not None:
            if self.process.poll() is None:
                self.process.terminate()
                try:
                    return_code = self.process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    return_code = self.process.wait(timeout=5)
            else:
                return_code = self.process.returncode
        self._flush_log()
        if self.log_file is not None and not self.log_file.closed:
            self.log_file.close()
        if self.server_log is not None:
            self.server_log.parent.mkdir(parents=True, exist_ok=True)
            if self.log_path is not None and self.log_path.exists():
                shutil.copyfile(self.log_path, self.server_log)
        if self.work_dir is not None:
            self.work_dir.cleanup()
        return return_code

    def alive(self):
        return self.process is not None and self.process.poll() is None


class VoiceStreamDisconnect(unittest.TestCase):
    def test_stream_disconnect_immediately_reusable(self):
        base_lm, acoustic = WEIGHTS
        server = ServerProcess(BIN_DIR, WEIGHTS, TLS, SERVER_LOG, STARTUP_TIMEOUT)
        exit_code = None
        try:
            server.start()
            port = server.port

            status, headers, body = http_json(port, "GET", "/health", timeout=10.0)
            self.assertEqual(status, 200, body[:200])
            self.assertEqual(headers.get("x-engine"), "voxcpm2")
            self.assertEqual(json.loads(body), {"status": "ok", "engine": "voxcpm2"})

            status, headers, body = http_json(
                port, "GET", "/v1/audio/speech/models", timeout=10.0)
            self.assertEqual(status, 200, body[:200])
            models = json.loads(body)
            self.assertEqual(models.get("object"), "list")
            self.assertTrue(models.get("data"), models)
            model = models["data"][0]
            self.assertEqual(model.get("id"), "voxcpm")
            rate = model.get("sample_rate")
            self.assertIsInstance(rate, int)
            self.assertGreater(rate, 0)
            expected_header = streaming_wav_header(rate)

            base = {
                "model": "voxcpm",
                "seed": 42,
                "inference_timesteps": 2,
            }
            negative_cases = (
                ("empty input", dict(base, input="", max_steps=1),
                 '"input" is required'),
                ("unknown model", dict(base, input="Hi", model="not-voxcpm",
                                       max_steps=1), "unknown model"),
            )
            for label, payload, expected_message in negative_cases:
                status, _headers, body = http_json(
                    port, "POST", "/v1/audio/speech/stream", payload,
                    timeout=10.0)
                self.assertEqual(status, 500, (label, body[:200]))
                error = json.loads(body).get("error", {})
                self.assertEqual(error.get("type"), "invalid_request_error",
                                 (label, body[:200]))
                self.assertIn(expected_message, error.get("message", ""),
                              (label, body[:200]))
                print(
                    f"RECORD negative[{label}]: status={status} "
                    f"type={error.get('type')}",
                    flush=True,
                )
            first_payload = dict(
                base,
                input="A longer speech synthesis request for disconnect reuse.",
                max_steps=32,
            )
            first = perform_stream(
                port, "/v1/audio/speech/stream", first_payload,
                timeout=REQUEST_TIMEOUT, stop_after_first_audio=True)
            print(
                "RECORD first: "
                f"status={first['status']} header_bytes={len(first['header'])} "
                f"first_audio_chunk_bytes={first['first_audio_chunk_bytes']} "
                f"first_audio_time_s={first['first_audio_time_s'] if first['first_audio_time_s'] is not None else -1:.3f} "
                f"elapsed_s={first['elapsed_s']:.3f} "
                f"termination={first['termination']}",
                flush=True,
            )
            first_problems = []
            if first["status"] != 200:
                first_problems.append(
                    f"first stream status {first['status']} != 200 "
                    f"(body={first['error_body'][:160]!r})")
            if first["termination"] == "timeout_in_response_headers" or \
                    first["termination"].startswith("timeout_in_"):
                first_problems.append(
                    f"first stream timed out: termination={first['termination']}")
            if first["first_audio_chunk_bytes"] <= 0:
                first_problems.append(
                    "first stream produced no audio chunk "
                    f"(header_bytes={len(first['header'])}, "
                    f"termination={first['termination']})")
            if first["termination"] != FIRST_DISCONNECT_TERMINAL:
                first_problems.append(
                    f"first stream did not reach first audio chunk before disconnect: "
                    f"termination={first['termination']}")
            if bytes(first["header"]) != expected_header:
                first_problems.append(
                    f"first stream WAV streaming header mismatch "
                    f"(got={bytes(first['header'])!r})")
            if first_problems:
                self.fail("disconnect setup failed: " + "; ".join(first_problems))

            retry_payload = dict(
                base,
                input="Immediate retry synthesis after disconnect.",
                max_steps=8,
            )
            retry_started = time.monotonic()
            retry = perform_stream(
                port, "/v1/audio/speech/stream", retry_payload,
                timeout=RETRY_TIMEOUT, stop_after_first_audio=False)
            retry_wall_s = time.monotonic() - retry_started
            retry_header_ok = bytes(retry["header"]) == expected_header
            retry_peak = pcm16_peak(bytes(retry["audio"]))

            health_status = None
            health_error = None
            try:
                health_status, _headers, health_body = http_json(
                    port, "GET", "/health", timeout=10.0)
            except Exception as exc:
                health_error = f"{type(exc).__name__}: {exc}"
            alive_before_stop = server.alive()
        finally:
            exit_code = server.stop()
            log_text = server.log_text

        shutdown_logged = "Shutting down..." in log_text
        error_markers = [
            marker for marker in (
                "inconsistent sequence positions",
                "prefill failed",
                "decode_step failed",
                "generation failed",
                "llama_decode failed",
            ) if marker in log_text
        ]
        print(
            "RECORD retry: "
            f"status={retry['status']} audio_bytes={len(retry['audio'])} "
            f"audio_chunks={retry['audio_chunk_count']} peak_pcm16={retry_peak} "
            f"wall_s={retry_wall_s:.3f} termination={retry['termination']} "
            f"wav_header_ok={retry_header_ok}",
            flush=True,
        )
        print(
            "RECORD termination: "
            f"server_exit_code={exit_code} shutdown_logged={shutdown_logged} "
            f"health_status={health_status} health_error={health_error} "
            f"server_error_markers={error_markers}",
            flush=True,
        )

        problems = []
        if retry["status"] != 200:
            problems.append(
                f"second request status {retry['status']} != 200 "
                f"(body={retry['error_body'][:160]!r})")
        if retry["termination"] != STREAM_TERMINAL:
            problems.append(
                f"second request termination event {retry['termination']!r} "
                f"!= {STREAM_TERMINAL!r}")
        if retry["termination"].startswith("timeout_"):
            problems.append(
                f"second request timed out after {retry_wall_s:.3f}s "
                f"({retry['termination']}); server stuck busy or unresponsive")
        if len(retry["audio"]) == 0:
            problems.append("second request returned empty audio (0 bytes)")
        elif len(retry["audio"]) % 2:
            problems.append(
                f"second request audio length {len(retry['audio'])} is not PCM16 aligned")
        if len(retry["audio"]) > 0 and retry_peak <= 0:
            problems.append(
                f"second request audio is silent/all-zero (peak_pcm16={retry_peak})")
        if retry["status"] == 200 and not retry_header_ok:
            problems.append(
                f"second request WAV streaming header mismatch "
                f"(got={bytes(retry['header'])!r})")
        if not alive_before_stop:
            problems.append("server process exited during immediate retry (not reusable)")
        if health_status != 200:
            problems.append(
                f"health after retry status={health_status} error={health_error}")
        if exit_code != 0:
            problems.append(
                f"server termination exit code {exit_code} != 0 "
                "(stuck or unclean shutdown)")
        if not shutdown_logged:
            problems.append("server log missing clean 'Shutting down...' termination event")
        if error_markers:
            problems.append(
                "server log contains generation corruption/error markers after "
                f"disconnect: {error_markers}")
        self.assertEqual(
            problems, [],
            "stream disconnect immediate reuse failed: " + "; ".join(problems)
            + f" | first_audio_chunk_bytes={first['first_audio_chunk_bytes']}"
            + f" retry_status={retry['status']}"
            + f" retry_audio_bytes={len(retry['audio'])}"
            + f" retry_termination={retry['termination']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin-dir", type=Path, required=True,
                        help="directory containing llama-tts-server")
    parser.add_argument("--base-lm", type=Path,
                        help="VoxCPM2 BaseLM GGUF (required for model-backed test)")
    parser.add_argument("--acoustic", type=Path,
                        help="VoxCPM2 Acoustic GGUF (required for model-backed test)")
    parser.add_argument("--tls", action="store_true",
                        help="use TLS (requires local openssl to create temp cert/key)")
    parser.add_argument("--server-log", type=Path,
                        help="optional path to preserve server stdout/stderr log")
    parser.add_argument("--startup-timeout", type=float, default=60.0)
    parser.add_argument("--request-timeout", type=float, default=120.0)
    parser.add_argument("--retry-timeout", type=float, default=60.0)
    parser.add_argument("--network-isolated", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    global BIN_DIR, WEIGHTS, TLS, SERVER_LOG
    global STARTUP_TIMEOUT, REQUEST_TIMEOUT, RETRY_TIMEOUT
    BIN_DIR = args.bin_dir.resolve()
    if not (BIN_DIR / "llama-tts-server").is_file():
        parser.error(f"missing binary {BIN_DIR / 'llama-tts-server'}")
    if args.base_lm is None and args.acoustic is None:
        print("SKIP: --base-lm and --acoustic are required for model-backed "
              "VoxCPM2 disconnect-reuse test; no request was sent", file=sys.stderr)
        return 77
    if args.base_lm is None or args.acoustic is None:
        parser.error("supply both --base-lm and --acoustic")
    weight_paths = (args.base_lm.resolve(), args.acoustic.resolve())
    for path in weight_paths:
        if not path.is_file():
            parser.error(f"missing VoxCPM2 weight {path}")
    WEIGHTS = (str(weight_paths[0]), str(weight_paths[1]))
    TLS = args.tls
    SERVER_LOG = args.server_log.resolve() if args.server_log else None
    STARTUP_TIMEOUT = args.startup_timeout
    REQUEST_TIMEOUT = args.request_timeout
    RETRY_TIMEOUT = args.retry_timeout

    result = enter_network_namespace()
    if result is not None:
        return result

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(VoiceStreamDisconnect)
    run = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if run.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
