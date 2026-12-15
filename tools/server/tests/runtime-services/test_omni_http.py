#!/usr/bin/env python3
"""Real model-backed single-turn HTTP session test for llama-omni-server.

Covers C11/C17: start the Omni HTTP server on loopback and chain
  POST /v1/stream/omni_init
  POST /v1/stream/update_session_config
  POST /v1/stream/prefill
  POST /v1/stream/decode (SSE, non-empty text and terminal markers)
  WS /backend session.init + POST /sessions/<id>/close + stale close check
  health after close and ordered server teardown

By default the server runs inside a private Linux network namespace containing only
loopback (unshare --user --map-root-user --net). This keeps even a server build
that ignores --host (and binds 0.0.0.0) off the host network. For a trusted
server known to honor --host on a runner without namespace support, explicitly
pass --host-loopback. This requires the live listener to bind only 127.0.0.1.

The model-backed session requires a complete Omni LLM/vision/audio bundle next
to the LLM path. If any required weight file is absent or still has an aria2
sidecar / sparse unfinished allocation, the test records the gap, runs no
weighted request, and exits 77 (skip) unless --allow-incomplete-weights is given
for a diagnostic failure run.

Standalone usage (from any directory):
  python3 tools/server/tests/runtime-services/test_omni_http.py \
    --bin-dir /path/to/bin \
    --model /path/to/MiniCPM-o-4_5-Q4_K_M.gguf \
    --record /path/to/record.json

No third-party Python packages are required.
"""
from __future__ import annotations

import argparse
import base64
import fcntl
import hashlib
import http.client
import json
import os
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

SIOCGIFFLAGS = 0x8913
SIOCSIFFLAGS = 0x8914
IFF_UP = 0x1
WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
NETNS_ENV = "T0019_OMNI_HTTP_NETNS"


class TestFailure(RuntimeError):
    pass


class WeightSkip(RuntimeError):
    pass


def require(condition: bool, message: str) -> None:
    if not condition:
        raise TestFailure(message)


def bring_up_loopback() -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        ifr = struct.pack("16sH22x", b"lo", 0)
        flags = struct.unpack("16sH22x", fcntl.ioctl(sock.fileno(), SIOCGIFFLAGS, ifr))[1]
        fcntl.ioctl(sock.fileno(), SIOCSIFFLAGS, struct.pack("16sH22x", b"lo", flags | IFF_UP))


def enter_isolated_netns() -> None:
    if os.environ.get(NETNS_ENV) != "1":
        if shutil.which("unshare") is None:
            raise WeightSkip("unshare is unavailable; cannot isolate loopback")
        os.environ[NETNS_ENV] = "1"
        try:
            os.execvp("unshare", [
                "unshare", "--user", "--map-root-user", "--net",
                sys.executable, *sys.argv,
            ])
        except OSError as exc:
            raise WeightSkip(f"unshare failed: {exc}") from exc
    names = sorted(name for _, name in socket.if_nameindex())
    require(names == ["lo"], f"expected only private loopback in netns, got {names!r}")
    bring_up_loopback()


def find_free_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def describe_transport_error(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


def http_request(
    host: str,
    port: int,
    method: str,
    path: str,
    payload: dict | None = None,
    timeout: float = 60.0,
) -> tuple[int, dict[str, str], object, str]:
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        headers: dict[str, str] = {}
        body = None
        if payload is not None:
            body = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        conn.request(method, path, body=body, headers=headers)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        hdrs = {k.lower(): v for k, v in resp.getheaders()}
        try:
            parsed: object = json.loads(raw) if raw.strip() else None
        except json.JSONDecodeError:
            parsed = None
        return resp.status, hdrs, parsed, raw
    finally:
        conn.close()


def check_health(host: str, port: int, path: str = "/health", timeout: float = 10.0) -> dict:
    status, hdrs, data, raw = http_request(host, port, "GET", path, timeout=timeout)
    require(status == 200, f"GET {path} status={status} body={raw!r}")
    require(isinstance(data, dict), f"GET {path} body is not an object: {raw!r}")
    require(type(data.get("status")) is str and data.get("status") == "ok",
            f"GET {path} bad status field: {data!r}")
    require(type(data.get("engine")) is str and data.get("engine") == "comni",
            f"GET {path} bad engine field: {data!r}")
    require(hdrs.get("x-engine") == "comni", f"GET {path} missing X-Engine=comni: {hdrs!r}")
    return {"status": status, "headers": hdrs, "body": data}


def wait_for_health(proc: subprocess.Popen[bytes], host: str, port: int, timeout: float) -> dict:
    deadline = time.monotonic() + timeout
    last_err: str | None = None
    while time.monotonic() < deadline:
        rc = proc.poll()
        if rc is not None:
            raise TestFailure(f"llama-omni-server exited before listening with code {rc}")
        try:
            return check_health(host, port, "/health", timeout=min(2.0, max(0.2, deadline - time.monotonic())))
        except (OSError, http.client.HTTPException, TestFailure) as exc:
            last_err = describe_transport_error(exc)
            time.sleep(0.1)
    raise TestFailure(f"health check did not become ready within {timeout}s: {last_err}")


def decode_proc_net_addr(hex_addr: str) -> str:
    raw = bytes.fromhex(hex_addr)
    if len(raw) == 4:
        return ".".join(str(b) for b in raw[::-1])
    # /proc/net/tcp6 stores four little-endian 32-bit words.
    words = [raw[i:i + 4][::-1] for i in range(0, 16, 4)]
    return ":".join(f"{int.from_bytes(word, 'big'):08x}" for word in words)


def listener_addresses(port: int) -> list[str]:
    found: list[str] = []
    for filename in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            lines = Path(filename).read_text().splitlines()[1:]
        except OSError:
            continue
        for line in lines:
            parts = line.split()
            if len(parts) < 4 or parts[3] != "0A":
                continue
            host_hex, port_hex = parts[1].split(":")
            if int(port_hex, 16) == port:
                found.append(decode_proc_net_addr(host_hex))
    return sorted(set(found))


def tail_text(path: Path, lines: int = 80) -> str:
    try:
        content = path.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(content[-lines:])
    except OSError as exc:
        return f"<unable to read {path}: {exc}>"


def validate_weight_file(path: Path, label: str, allow_incomplete: bool) -> dict:
    info: dict = {"label": label, "path": str(path), "exists": path.is_file()}
    if not path.is_file():
        if allow_incomplete:
            raise TestFailure(f"missing required {label} weight: {path}")
        raise WeightSkip(f"missing required {label} weight: {path}")
    st = path.stat()
    sidecar = Path(str(path) + ".aria2")
    allocated = st.st_blocks * 512
    info.update({
        "size": st.st_size,
        "allocated": allocated,
        "aria2_sidecar": sidecar.exists(),
    })
    incomplete_reasons: list[str] = []
    if st.st_size == 0:
        incomplete_reasons.append("zero size")
    if sidecar.exists():
        incomplete_reasons.append("aria2 sidecar present")
    # aria2 --file-allocation=none leaves sparse holes while incomplete.
    if allocated < st.st_size:
        incomplete_reasons.append(f"sparse/unfinished allocation {allocated} < {st.st_size}")
    info["incomplete_reasons"] = incomplete_reasons
    if incomplete_reasons:
        if allow_incomplete:
            info["attempted_incomplete"] = True
        else:
            raise WeightSkip(f"incomplete {label} weight {path}: {', '.join(incomplete_reasons)}")
    return info


def validate_weights(model: Path, allow_incomplete: bool) -> list[dict]:
    root = model.parent
    required = [
        ("LLM", model),
        ("vision", root / "vision" / "MiniCPM-o-4_5-vision-F16.gguf"),
        ("audio", root / "audio" / "MiniCPM-o-4_5-audio-F16.gguf"),
    ]
    results: list[dict] = []
    skip_reasons: list[str] = []
    for label, path in required:
        try:
            results.append(validate_weight_file(path, label, allow_incomplete))
        except WeightSkip as exc:
            results.append({
                "label": label,
                "path": str(path),
                "exists": path.is_file(),
                "incomplete_reasons": [str(exc)],
            })
            skip_reasons.append(str(exc))
    if skip_reasons:
        raise WeightSkip("; ".join(skip_reasons))
    return results


def http_sse_decode(host: str, port: int, payload: dict, timeout: float) -> dict:
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        body = json.dumps(payload).encode("utf-8")
        conn.request("POST", "/v1/stream/decode", body=body,
                     headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        ctype = (resp.getheader("Content-Type") or "").lower()
        status = resp.status
        require(status == 200, f"SSE decode status={status}")
        require("text/event-stream" in ctype, f"SSE decode Content-Type={ctype!r}")

        deadline = time.monotonic() + timeout
        events: list[dict] = []
        fragments: list[str] = []
        raw_lines: list[str] = []
        saw_done = False

        while True:
            remaining = deadline - time.monotonic()
            require(remaining > 0, f"SSE decode read timed out after {timeout}s")
            if conn.sock is not None:
                conn.sock.settimeout(remaining)
            line_bytes = resp.readline()
            if not line_bytes:
                break
            line = line_bytes.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            raw_lines.append(line)
            require(line.startswith("data:"), f"unexpected SSE line: {line!r}")
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                saw_done = True
                break
            try:
                event = json.loads(data_str)
            except json.JSONDecodeError as exc:
                raise TestFailure(f"SSE event is not JSON: {data_str!r}") from exc
            require(isinstance(event, dict), f"SSE event is not object: {event!r}")
            require(type(event.get("content")) is str,
                    f"SSE event content is not string: {event!r}")
            require(type(event.get("stop")) is bool,
                    f"SSE event stop is not bool: {event!r}")
            require(type(event.get("is_listen")) is bool,
                    f"SSE event is_listen is not bool: {event!r}")
            require(type(event.get("end_of_turn")) is bool,
                    f"SSE event end_of_turn is not bool: {event!r}")
            events.append(event)
            if event["content"]:
                fragments.append(event["content"])

        require(saw_done, "SSE decode ended without data: [DONE]")
        require(bool(events), "SSE decode emitted zero events")
        require(all(not e["stop"] and not e["end_of_turn"] and not e["is_listen"]
                    for e in events[:-1]), "premature terminal SSE event")
        require(events[-1] == {
            "content": "", "stop": True, "is_listen": False, "end_of_turn": True,
        }, f"unexpected terminal SSE event: {events[-1]!r}")
        if conn.sock is not None:
            conn.sock.settimeout(min(5.0, max(0.2, deadline - time.monotonic())))
        require(resp.read(4) in (b"", b"\n", b"\r\n"), "extra SSE data after [DONE]")
        text = "".join(fragments)
        require(bool(text), f"SSE decode emitted no non-empty text: {events!r}")
        return {
            "status": status,
            "content_type": ctype,
            "events": events,
            "raw_lines": raw_lines,
            "text": text,
        }
    finally:
        conn.close()


class MiniWS:
    """Minimal RFC6455 client used only to obtain a session_id and close it."""

    def __init__(self, host: str, port: int, path: str, timeout: float) -> None:
        self.sock = socket.create_connection((host, port), timeout=timeout)
        self._buf = bytearray()
        try:
            key = base64.b64encode(os.urandom(16)).decode("ascii")
            request = (
                f"GET {path} HTTP/1.1\r\n"
                f"Host: {host}:{port}\r\n"
                "Upgrade: websocket\r\n"
                "Connection: Upgrade\r\n"
                f"Sec-WebSocket-Key: {key}\r\n"
                "Sec-WebSocket-Version: 13\r\n\r\n"
            ).encode("ascii")
            self.sock.sendall(request)
            deadline = time.monotonic() + timeout
            while b"\r\n\r\n" not in self._buf:
                self._fill(deadline)
            index = self._buf.index(b"\r\n\r\n")
            head = bytes(self._buf[:index]).decode("iso-8859-1")
            del self._buf[:index + 4]
            lines = head.split("\r\n")
            require(bool(lines) and " 101 " in lines[0], f"WS handshake failed: {lines[:1]!r}")
            headers: dict[str, str] = {}
            for line in lines[1:]:
                if ":" in line:
                    k, v = line.split(":", 1)
                    headers[k.strip().lower()] = v.strip()
            expected = base64.b64encode(
                hashlib.sha1((key + WS_GUID).encode("ascii")).digest()
            ).decode("ascii")
            require(headers.get("sec-websocket-accept") == expected,
                    f"WS bad Sec-WebSocket-Accept: {headers!r}")
        except Exception:
            self.close()
            raise

    def __enter__(self) -> "MiniWS":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _fill(self, deadline: float) -> None:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("WebSocket read timed out")
        self.sock.settimeout(remaining)
        chunk = self.sock.recv(4096)
        if not chunk:
            raise EOFError("WebSocket closed by peer")
        self._buf.extend(chunk)

    def _recv_exact(self, size: int, deadline: float) -> bytes:
        while len(self._buf) < size:
            self._fill(deadline)
        out = bytes(self._buf[:size])
        del self._buf[:size]
        return out

    def send_frame(self, opcode: int, payload: bytes) -> None:
        length = len(payload)
        if length < 126:
            header = struct.pack("!BB", 0x80 | opcode, 0x80 | length)
        elif length < 65536:
            header = struct.pack("!BBH", 0x80 | opcode, 0x80 | 126, length)
        else:
            header = struct.pack("!BBQ", 0x80 | opcode, 0x80 | 127, length)
        mask = os.urandom(4)
        masked = bytes(byte ^ mask[i & 3] for i, byte in enumerate(payload))
        self.sock.sendall(header + mask + masked)

    def send_json(self, obj: dict) -> None:
        self.send_frame(0x1, json.dumps(obj).encode("utf-8"))

    def recv_frame(self, timeout: float) -> tuple[int, bytes]:
        deadline = time.monotonic() + timeout
        message_opcode: int | None = None
        parts: list[bytes] = []
        while True:
            b0, b1 = self._recv_exact(2, deadline)
            fin = bool(b0 & 0x80)
            opcode = b0 & 0x0F
            masked = bool(b1 & 0x80)
            length = b1 & 0x7F
            if length == 126:
                length = struct.unpack("!H", self._recv_exact(2, deadline))[0]
            elif length == 127:
                length = struct.unpack("!Q", self._recv_exact(8, deadline))[0]
            mask = self._recv_exact(4, deadline) if masked else None
            data = self._recv_exact(length, deadline)
            if mask is not None:
                data = bytes(byte ^ mask[i & 3] for i, byte in enumerate(data))
            if opcode == 0x9:
                self.send_frame(0xA, data)
                continue
            if opcode == 0xA:
                continue
            if opcode == 0x8:
                return 0x8, data
            if opcode != 0x0:
                message_opcode = opcode
            parts.append(data)
            if fin:
                return (message_opcode if message_opcode is not None else opcode), b"".join(parts)

    def recv_json(self, timeout: float) -> dict:
        opcode, data = self.recv_frame(timeout)
        require(opcode == 0x1, f"expected WS text frame, got op={opcode:#x} data={data!r}")
        try:
            obj = json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise TestFailure(f"WS frame is not JSON: {data!r}") from exc
        require(isinstance(obj, dict), f"WS JSON is not object: {obj!r}")
        return obj

    def close(self) -> None:
        try:
            self.sock.close()
        except OSError:
            pass


def repo_default_ref_audio() -> Path | None:
    # tools/server/tests/runtime-services/test_omni_http.py -> repository root
    repo_root = Path(__file__).resolve().parents[4]
    candidate = repo_root / "tools" / "omni" / "assets" / "default_ref_audio" / "default_ref_audio.wav"
    return candidate if candidate.is_file() else None


def stage_ref_audio(workdir: Path, explicit: Path | None) -> Path | None:
    ref = explicit.resolve() if explicit is not None else repo_default_ref_audio()
    if ref is None or not ref.is_file():
        return None
    # omni.cpp stream_prefill looks for this path relative to the server cwd.
    target = workdir / "tools" / "omni" / "assets" / "default_ref_audio" / "default_ref_audio.wav"
    target.parent.mkdir(parents=True, exist_ok=True)
    os.symlink(ref, target)
    return target


def write_record(path: Path | None, record: dict) -> None:
    if path is None:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    except OSError as exc:
        print(f"warning: failed to write record {path}: {exc}", file=sys.stderr)


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Real model-backed single-turn HTTP session test for llama-omni-server"
    )
    parser.add_argument("--bin-dir", required=True, help="directory containing llama-omni-server and its libraries")
    parser.add_argument("--model", required=True, help="path to MiniCPM-o LLM GGUF (sub-models resolved beside it)")
    parser.add_argument("--log-file", help="optional path to save the server stdout/stderr log")
    parser.add_argument("--record", help="optional JSON path for the full HTTP session record")
    parser.add_argument("--init-timeout", type=float, default=300.0, help="timeout for omni_init (seconds)")
    parser.add_argument("--req-timeout", type=float, default=300.0, help="timeout for HTTP/WS requests (seconds)")
    parser.add_argument("--threads", type=int, default=4, help="CPU threads passed to the server (-t, default 4)")
    parser.add_argument("--max-new-tokens", type=int, default=8, help="decode token bound (-n, default 8)")
    parser.add_argument("--ref-audio", help="optional reference WAV; defaults to repository default asset when present")
    parser.add_argument("--host-loopback", action="store_true",
                        help="use host loopback for a verified --host implementation and enforce its bind address")
    parser.add_argument("--require-loopback-bind", action="store_true",
                        help="assert the listening socket binds 127.0.0.1 rather than wildcard 0.0.0.0")
    parser.add_argument("--allow-incomplete-weights", action="store_true",
                        help="attempt model-backed requests even when a weight file is incomplete (diagnostic only)")
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    bin_dir = Path(args.bin_dir).resolve()
    server_bin = bin_dir / "llama-omni-server"
    model = Path(args.model).resolve()
    record: dict = {
        "test": "T0019 Omni single-turn HTTP session",
        "started_unix": time.time(),
        "bin_dir": str(bin_dir),
        "bin_dir_resolved": str(bin_dir.resolve()),
        "server_bin": str(server_bin),
        "model": str(model),
        "threads": args.threads,
        "steps": [],
        "status": "failed",
    }
    record_path = Path(args.record).resolve() if args.record else None
    if not server_bin.is_file():
        print(f"FAIL: missing server binary: {server_bin}", file=sys.stderr)
        record["error"] = f"missing server binary: {server_bin}"
        write_record(record_path, record)
        return 1

    workdir: Path | None = None
    proc: subprocess.Popen[bytes] | None = None
    log_fp = None
    log_path: Path | None = Path(args.log_file).resolve() if args.log_file else None
    try:
        if not args.host_loopback:
            enter_isolated_netns()
        host = "127.0.0.1"
        port = find_free_port(host)
        record["host"] = host
        record["port"] = port
        record["private_netns"] = not args.host_loopback
        record["interfaces"] = sorted(name for _, name in socket.if_nameindex())

        workdir = Path(tempfile.mkdtemp(prefix="t0019-omni-http-"))
        record["ref_audio_staged"] = str(stage_ref_audio(workdir, Path(args.ref_audio) if args.ref_audio else None) or "")
        if log_path is None:
            log_path = workdir / "server.log"
        if log_path.parent != workdir:
            log_path.parent.mkdir(parents=True, exist_ok=True)

        env = {k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_ARG_", "LLAMA_MOE_"))}
        env["TMPDIR"] = str(workdir)
        lib_dirs = [str(bin_dir)]
        sibling_lib = bin_dir.parent / "lib"
        if sibling_lib.is_dir():
            lib_dirs.append(str(sibling_lib))
        if env.get("LD_LIBRARY_PATH"):
            lib_dirs.append(env["LD_LIBRARY_PATH"])
        env["LD_LIBRARY_PATH"] = ":".join(lib_dirs)
        record["ld_library_path"] = env["LD_LIBRARY_PATH"]

        cmd = [
            str(server_bin),
            "-m", str(model),
            "--offline",
            "--host", host,
            "--port", str(port),
            "-ngl", "0",
            "-t", str(args.threads),
            "-c", "2048",
            "-n", str(args.max_new_tokens),
            "--temp", "0",
        ]
        record["command"] = cmd
        record["server_log"] = str(log_path)
        log_fp = open(log_path, "wb")
        proc = subprocess.Popen(
            cmd, cwd=workdir, env=env, stdin=subprocess.DEVNULL,
            stdout=log_fp, stderr=subprocess.STDOUT,
        )
        record["server_pid"] = proc.pid

        health = wait_for_health(proc, host, port, args.init_timeout)
        record["steps"].append({"name": "health", "kind": "http", "method": "GET", "path": "/health",
                                "response": health})
        listeners = listener_addresses(port)
        record["listener_addresses"] = listeners
        require(bool(listeners), f"no listening socket found for port {port}")
        if args.host_loopback or args.require_loopback_bind:
            require(listeners == ["127.0.0.1"],
                    f"server did not bind only 127.0.0.1: listeners={listeners!r}")

        # Weight validation happens after startup so a broken baseline listener is
        # reported as the startup failure it is, not hidden as a missing weight.
        try:
            weight_info = validate_weights(model, args.allow_incomplete_weights)
            record["weights"] = weight_info
        except WeightSkip as exc:
            record["weights_skip"] = str(exc)
            record["weights"] = []
            record["status"] = "skipped"
            record["skip_reason"] = str(exc)
            print(f"SKIP: {exc}", file=sys.stderr)
            return 77
        except TestFailure:
            record["status"] = "failed"
            raise

        def record_step(name: str, method: str, path: str, payload: dict | None,
                         timeout: float) -> tuple[int, dict, object, str]:
            started = time.monotonic()
            status, hdrs, data, raw = http_request(host, port, method, path, payload, timeout)
            record["steps"].append({
                "name": name,
                "kind": "http",
                "method": method,
                "path": path,
                "request": payload,
                "status": status,
                "headers": hdrs,
                "body": data,
                "raw_body": raw,
                "elapsed_s": round(time.monotonic() - started, 3),
            })
            return status, hdrs, data, raw

        omni_init_payload = {
            "media_type": 1,
            "use_tts": False,
            "duplex_mode": False,
            "output_dir": str(workdir),
        }
        status, _, data, raw = record_step(
            "omni_init", "POST", "/v1/stream/omni_init", omni_init_payload, args.init_timeout
        )
        require(status == 200, f"omni_init status={status} body={raw!r}")
        require(isinstance(data, dict), f"omni_init body is not object: {raw!r}")
        require(type(data.get("success")) is bool and data.get("success") is True,
                f"omni_init success field invalid: {raw!r}")

        status, _, data, raw = record_step(
            "update_session_config", "POST", "/v1/stream/update_session_config",
            {"media_type": 1}, args.req_timeout,
        )
        require(status == 200, f"update_session_config status={status} body={raw!r}")
        require(isinstance(data, dict), f"update_session_config body is not object: {raw!r}")
        require(type(data.get("success")) is bool and data.get("success") is True,
                f"update_session_config success field invalid: {raw!r}")

        for name, cnt, text in (
            ("prefill_init", 0, ""),
            ("prefill_turn", 1, "Reply with one word: hello."),
        ):
            payload = {"audio_path_prefix": "", "cnt": cnt}
            if text:
                payload["text"] = text
            status, _, data, raw = record_step(
                name, "POST", "/v1/stream/prefill", payload, args.req_timeout
            )
            require(status == 200, f"{name} status={status} body={raw!r}")
            require(isinstance(data, dict), f"{name} body is not object: {raw!r}")
            require(type(data.get("success")) is bool and data.get("success") is True,
                    f"{name} success field invalid: {raw!r}")
            require(type(data.get("audio_path_prefix")) is str and data.get("audio_path_prefix") == "",
                    f"{name} audio_path_prefix invalid: {raw!r}")
            require(type(data.get("cnt")) is int and data.get("cnt") == cnt,
                    f"{name} cnt field invalid: {raw!r}")

        started = time.monotonic()
        sse = http_sse_decode(
            host, port,
            {"stream": True, "debug_dir": str(workdir), "round_idx": 0},
            args.req_timeout,
        )
        record["steps"].append({
            "name": "decode_sse",
            "kind": "http_sse",
            "method": "POST",
            "path": "/v1/stream/decode",
            "request": {"stream": True, "debug_dir": str(workdir), "round_idx": 0},
            "response": sse,
            "elapsed_s": round(time.monotonic() - started, 3),
        })

        # Close is the HTTP completion primitive for a WS-created Omni session.
        # The legacy HTTP context and this WS session share the same loaded octx.
        with MiniWS(host, port, "/backend", timeout=args.req_timeout) as ws:
            init_msg = {"type": "session.init", "payload": {"mode": "turn_based", "use_tts": False}}
            ws.send_json(init_msg)
            created = ws.recv_json(args.req_timeout)
            record["steps"].append({
                "name": "ws_session_init",
                "kind": "websocket",
                "request": init_msg,
                "response": created,
            })
            require(created.get("type") == "session.created",
                    f"WS expected session.created, got {created!r}")
            session_id = created.get("session_id")
            require(type(session_id) is str and bool(session_id),
                    f"WS session_id invalid: {created!r}")
            require(created.get("mode") == "turn_based",
                    f"WS mode mismatch: {created!r}")

            status, _, data, raw = record_step(
                "session_close", "POST", f"/sessions/{session_id}/close", {}, args.req_timeout
            )
            require(status == 200, f"session close status={status} body={raw!r}")
            require(isinstance(data, dict), f"session close body is not object: {raw!r}")
            require(type(data.get("ok")) is bool and data.get("ok") is True,
                    f"session close ok field invalid: {raw!r}")
            require(type(data.get("closed")) is bool and data.get("closed") is True,
                    f"session close closed field invalid: {raw!r}")
            require(type(data.get("session_id")) is str and data.get("session_id") == session_id,
                    f"session close session_id invalid: {raw!r}")

            closed_event = None
            deadline = time.monotonic() + min(args.req_timeout, 15.0)
            while time.monotonic() < deadline:
                try:
                    opcode, payload = ws.recv_frame(timeout=max(0.2, deadline - time.monotonic()))
                except EOFError:
                    break
                if opcode == 0x1:
                    event = json.loads(payload.decode("utf-8"))
                    if isinstance(event, dict) and event.get("type") == "session.closed":
                        closed_event = event
                        break
                elif opcode == 0x8:
                    break
            record["steps"].append({
                "name": "ws_session_closed",
                "kind": "websocket",
                "response": closed_event,
            })
            require(closed_event is not None, "WS did not receive session.closed")
            require(closed_event.get("session_id") == session_id,
                    f"session.closed id mismatch: {closed_event!r}")
            require(closed_event.get("reason") == "client_closed",
                    f"session.closed reason mismatch: {closed_event!r}")

            status, _, data, raw = record_step(
                "session_close_stale", "POST", f"/sessions/{session_id}/close", {}, args.req_timeout
            )
            require(status == 404, f"stale session close status={status} body={raw!r}")
            require(isinstance(data, dict) and isinstance(data.get("error"), dict),
                    f"stale session close missing error object: {raw!r}")

        status, _, data, raw = record_step(
            "health_after_close", "GET", "/health", None, min(args.req_timeout, 10.0)
        )
        require(status == 200 and isinstance(data, dict) and data.get("status") == "ok",
                f"health after close failed: {status} {raw!r}")

        record["status"] = "passed"
        print(f"PASS: Omni single-turn HTTP session on {host}:{port} "
              f"(SSE text={sse['text']!r}, events={len(sse['events'])}, listeners={listeners})")
        return 0
    except WeightSkip as exc:
        record["status"] = "skipped"
        record["skip_reason"] = str(exc)
        print(f"SKIP: {exc}", file=sys.stderr)
        return 77
    except Exception as exc:
        record["status"] = "failed"
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["traceback"] = traceback.format_exc()
        print(f"FAIL: {record['error']}", file=sys.stderr)
        if log_path is not None:
            tail = tail_text(log_path)
            record["server_log_tail"] = tail
            print(f"--- server log tail ({log_path}) ---", file=sys.stderr)
            print(tail, file=sys.stderr)
        return 1
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5.0)
        if proc is not None:
            record["server_exit_code"] = proc.returncode
        if log_fp is not None:
            log_fp.close()
        if workdir is not None:
            # Keep only logs/records requested outside workdir; remove generated media.
            shutil.rmtree(workdir, ignore_errors=True)
        record["finished_unix"] = time.time()
        write_record(record_path, record)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
