#!/usr/bin/env python3
"""MobiInfer #28 T0020: Omni /backend WebSocket disconnect and reconnect.

Standalone run (Linux, loopback-only private network namespace):

  python3 tools/server/tests/runtime-services/test_omni_reconnect.py \
      --bin-dir "$BIN_DIR" \
      --model "$OMNI_MODEL_DIR/MiniCPM-o-4_5-Q4_K_M.gguf"

Optional: --log-file PATH keeps the raw llama-omni-server stdout/stderr.
The model directory must contain the sibling MiniCPM-o-4_5 vision/audio/tts
layout expected by tools/server/server-omni.cpp.  If the required model files
are absent the test exits 77 (SKIP) instead of fabricating a result.

The test starts llama-omni-server on an ephemeral 127.0.0.1 port inside an
unshare --user --map-root-user --net namespace (only loopback exists), creates
a turn_based /backend session with use_tts=false, disconnects after the first
non-empty text delta, reconnects, verifies no stale event arrived, generates a
second response, and checks event order, non-empty deltas, response.done
fields, and absence of identifiers from the aborted turn.

Only Python's standard library is used.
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
from pathlib import Path

SIOCGIFFLAGS = 0x8913
SIOCSIFFLAGS = 0x8914
IFF_UP = 0x1
WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def bring_up_loopback() -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        ifr = struct.pack("16sH22x", b"lo", 0)
        flags = struct.unpack("16sH22x", fcntl.ioctl(sock.fileno(), SIOCGIFFLAGS, ifr))[1]
        ifr = struct.pack("16sH22x", b"lo", flags | IFF_UP)
        fcntl.ioctl(sock.fileno(), SIOCSIFFLAGS, ifr)


def enter_isolated_netns(already_isolated: bool) -> None:
    if not already_isolated:
        if not shutil.which("unshare"):
            print("SKIP: private network namespace requires Linux unshare", file=sys.stderr)
            raise SystemExit(77)
        rc = subprocess.run([
            "unshare", "--user", "--map-root-user", "--net",
            sys.executable, str(Path(__file__).resolve()), *sys.argv[1:],
            "--network-isolated",
        ]).returncode
        raise SystemExit(rc)
    names = [name for _, name in socket.if_nameindex()]
    require(names == ["lo"], f"expected only private loopback, got {names!r}")
    bring_up_loopback()


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def log_tail(path: Path, limit: int = 1200) -> str:
    try:
        data = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return f"<cannot read server log {path}: {exc}>"
    return data[-limit:]


def wait_for_health(proc: subprocess.Popen[bytes], port: int, log_path: Path,
                    timeout: float = 30.0) -> None:
    deadline = time.monotonic() + timeout
    last_err: Exception | None = None
    while time.monotonic() < deadline:
        rc = proc.poll()
        if rc is not None:
            raise RuntimeError(
                f"llama-omni-server exited before health rc={rc}; log tail:\n{log_tail(log_path)}")
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2.0)
            try:
                conn.request("GET", "/health")
                resp = conn.getresponse()
                raw = resp.read()
            finally:
                conn.close()
            if resp.status == 200 and json.loads(raw) == {"status": "ok", "engine": "comni"}:
                return
        except Exception as exc:
            last_err = exc
            time.sleep(0.15)
    raise TimeoutError(
        f"server health timeout after {timeout}s: {last_err}; log tail:\n{log_tail(log_path)}")


class MiniWS:
    def __init__(self, port: int, timeout: float = 15.0) -> None:
        self.sock = socket.create_connection(("127.0.0.1", port), timeout=timeout)
        self._buf = bytearray()
        try:
            key = base64.b64encode(os.urandom(16)).decode("ascii")
            req = (
                "GET /backend HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{port}\r\n"
                "Upgrade: websocket\r\n"
                "Connection: Upgrade\r\n"
                f"Sec-WebSocket-Key: {key}\r\n"
                "Sec-WebSocket-Version: 13\r\n\r\n"
            ).encode("ascii")
            self.sock.sendall(req)
            deadline = time.monotonic() + timeout
            while b"\r\n\r\n" not in self._buf:
                self._fill(deadline)
            idx = self._buf.index(b"\r\n\r\n")
            head = bytes(self._buf[:idx]).decode("iso-8859-1")
            del self._buf[: idx + 4]
            lines = head.split("\r\n")
            require(bool(lines) and " 101 " in lines[0],
                    f"WebSocket handshake failed: {lines[:1]!r}")
            headers: dict[str, str] = {}
            for line in lines[1:]:
                if ":" in line:
                    k, v = line.split(":", 1)
                    headers[k.strip().lower()] = v.strip()
            expected = base64.b64encode(
                hashlib.sha1((key + WS_GUID).encode("ascii")).digest()).decode("ascii")
            require(headers.get("sec-websocket-accept") == expected,
                    f"bad Sec-WebSocket-Accept: {headers!r}")
        except Exception:
            self.close()
            raise

    def _fill(self, deadline: float) -> None:
        rem = deadline - time.monotonic()
        if rem <= 0:
            raise TimeoutError("WebSocket read timed out")
        self.sock.settimeout(rem)
        chunk = self.sock.recv(4096)
        if not chunk:
            raise EOFError("WebSocket closed by peer")
        self._buf.extend(chunk)

    def _recv_exact(self, n: int, deadline: float) -> bytes:
        while len(self._buf) < n:
            self._fill(deadline)
        out = bytes(self._buf[:n])
        del self._buf[:n]
        return out

    def send_frame(self, opcode: int, payload: bytes) -> None:
        n = len(payload)
        if n < 126:
            hdr = struct.pack("!BB", 0x80 | opcode, 0x80 | n)
        elif n < 65536:
            hdr = struct.pack("!BBH", 0x80 | opcode, 0x80 | 126, n)
        else:
            hdr = struct.pack("!BBQ", 0x80 | opcode, 0x80 | 127, n)
        mask = os.urandom(4)
        masked = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
        self.sock.sendall(hdr + mask + masked)

    def send_json(self, obj: dict) -> None:
        self.send_frame(0x1, json.dumps(obj).encode("utf-8"))

    def recv_frame(self, timeout: float) -> tuple[int, bytes]:
        deadline = time.monotonic() + timeout
        msg_op: int | None = None
        parts: list[bytes] = []
        while True:
            b0, b1 = self._recv_exact(2, deadline)
            fin = bool(b0 & 0x80)
            op = b0 & 0x0F
            masked = bool(b1 & 0x80)
            ln = b1 & 0x7F
            if ln == 126:
                ln = struct.unpack("!H", self._recv_exact(2, deadline))[0]
            elif ln == 127:
                ln = struct.unpack("!Q", self._recv_exact(8, deadline))[0]
            mask = self._recv_exact(4, deadline) if masked else None
            data = self._recv_exact(ln, deadline)
            if mask is not None:
                data = bytes(b ^ mask[i & 3] for i, b in enumerate(data))
            if op == 0x9:
                self.send_frame(0xA, data)
                continue
            if op == 0xA:
                continue
            if op == 0x8:
                return 0x8, data
            if op != 0x0:
                msg_op = op
            parts.append(data)
            if fin:
                return (msg_op if msg_op is not None else op), b"".join(parts)

    def recv_json(self, timeout: float) -> dict:
        op, data = self.recv_frame(timeout)
        require(op == 0x1, f"expected WS text frame, got op={op:#x} payload={data[:120]!r}")
        obj = json.loads(data.decode("utf-8"))
        require(isinstance(obj, dict), f"WS event is not a JSON object: {obj!r}")
        return obj

    def close(self) -> None:
        try:
            self.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        try:
            self.sock.close()
        except OSError:
            pass


def connect_session(port: int, timeout: float) -> tuple[MiniWS, dict]:
    ws = MiniWS(port, timeout=min(10.0, timeout))
    try:
        ws.send_json({"type": "session.init",
                      "payload": {"mode": "turn_based", "use_tts": False}})
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            require(remaining > 0, "session.created timeout")
            try:
                ev = ws.recv_json(remaining)
            except TimeoutError as exc:
                raise TimeoutError("session.created timeout") from exc
            except (EOFError, ConnectionError, OSError) as exc:
                raise RuntimeError(
                    f"server closed /backend before session.created: {type(exc).__name__}: {exc}")
            require(ev.get("type") == "session.created",
                    f"expected session.created, got {ev!r}")
            require(ev.get("mode") == "turn_based", f"wrong session mode: {ev!r}")
            sid = ev.get("session_id")
            require(isinstance(sid, str) and bool(sid), f"invalid session_id: {ev!r}")
            return ws, ev
    except Exception:
        ws.close()
        raise


def expect_no_event(ws: MiniWS, seconds: float, context: str) -> None:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        try:
            ev = ws.recv_json(max(0.05, deadline - time.monotonic()))
        except (TimeoutError, socket.timeout):
            return
        raise RuntimeError(f"unexpected stale/extra event {context}: {ev!r}")


def first_turn(ws: MiniWS, sid: str, timeout: float) -> tuple[str, str, str]:
    prompt = "Write one short sentence about the sea."
    ws.send_json({"type": "input.append", "input": {
        "messages": [{"role": "user", "content": prompt}],
        "streaming": True,
        "generation": {"max_new_tokens": 24},
    }})
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        ev = ws.recv_json(max(0.1, deadline - time.monotonic()))
        if ev.get("type") == "response.output.delta" and ev.get("kind") == "text":
            text = ev.get("text")
            require(isinstance(text, str) and bool(text),
                    f"first turn emitted empty text delta: {ev!r}")
            require(ev.get("session_id") == sid, f"first turn wrong session_id: {ev!r}")
            rid = ev.get("response_id")
            require(isinstance(rid, str) and bool(rid), f"first turn missing response_id: {ev!r}")
            return sid, rid, text
        require(ev.get("type") != "response.done",
                f"first turn completed before any text delta: {ev!r}")
    raise TimeoutError("no first-turn text delta before timeout")


def reconnect_session(port: int, old_sid: str, retry_timeout: float,
                      init_timeout: float) -> tuple[MiniWS, dict, int]:
    deadline = time.monotonic() + retry_timeout
    attempts = 0
    last_err: Exception | None = None
    while time.monotonic() < deadline:
        attempts += 1
        try:
            ws, ev = connect_session(port, min(init_timeout, max(0.5, deadline - time.monotonic())))
        except (RuntimeError, OSError) as exc:
            last_err = exc
            time.sleep(0.25)
            continue
        new_sid = ev.get("session_id")
        require(new_sid != old_sid, f"reconnect reused old session_id {old_sid!r}")
        print(f"[ok] reconnected after {attempts} attempt(s) in "
              f"{retry_timeout - max(0.0, deadline - time.monotonic()):.2f}s "
              f"(new session {new_sid})")
        return ws, ev, attempts
    raise RuntimeError(
        f"could not establish a new /backend session within {retry_timeout}s "
        f"after {attempts} attempt(s); last error: {last_err!r}")


def second_turn(ws: MiniWS, sid: str, timeout: float) -> list[dict]:
    prompt = "Answer in one short sentence: what is two plus two?"
    ws.send_json({"type": "input.append", "input": {
        "messages": [{"role": "user", "content": prompt}],
        "streaming": True,
        "generation": {"max_new_tokens": 24},
    }})
    events: list[dict] = []
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            ev = ws.recv_json(max(0.1, deadline - time.monotonic()))
        except (EOFError, ConnectionError, OSError) as exc:
            raise RuntimeError(
                f"new /backend connection closed after {len(events)} event(s): "
                f"{type(exc).__name__}: {exc}")
        events.append(ev)
        if ev.get("type") == "response.done":
            return events
    raise TimeoutError(f"second turn did not finish (received {len(events)} events)")


def validate_second_turn(events: list[dict], sid: str,
                         old_sid: str, old_rid: str) -> str:
    require(bool(events), "second turn emitted zero events")
    done = events[-1]
    require(done.get("type") == "response.done",
            f"second turn did not end with response.done: last={done!r}")
    deltas = events[:-1]
    require(bool(deltas), "second turn emitted no output deltas before response.done")
    expected_rid = f"{sid}_resp_1"
    for ev in deltas:
        require(ev.get("type") == "response.output.delta",
                f"second turn event out of order: {ev!r}")
        require(ev.get("kind") == "text",
                f"second turn unexpected delta kind: {ev!r}")
        require(ev.get("session_id") == sid,
                f"second turn wrong session_id: {ev!r}")
        require(ev.get("response_id") == expected_rid,
                f"second turn wrong response_id (expected {expected_rid}): {ev!r}")
        require(ev.get("session_id") != old_sid and ev.get("response_id") != old_rid,
                f"second turn leaked old turn identifiers: {ev!r}")
        text = ev.get("text")
        require(isinstance(text, str) and bool(text),
                f"second turn empty/non-string delta text: {ev!r}")

    joined = "".join(ev["text"] for ev in deltas)
    require(bool(joined), "second turn produced empty joined text")
    require(done.get("session_id") == sid,
            f"response.done wrong session_id: {done!r}")
    require(done.get("response_id") == expected_rid,
            f"response.done wrong response_id (expected {expected_rid}): {done!r}")
    require(done.get("reason") == "turn_end",
            f"response.done wrong reason: {done!r}")
    require(done.get("text") == joined,
            f"response.done text mismatch: done={done.get('text')!r} deltas={joined!r}")
    require(done.get("audio") is None,
            f"text-only response.done unexpectedly carried audio: {done!r}")
    return joined


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Omni /backend WebSocket disconnect/reconnect regression test")
    parser.add_argument("--bin-dir", required=True,
                        help="Install bin directory containing llama-omni-server and its libraries")
    parser.add_argument("--model", required=True,
                        help="Path to MiniCPM-o-4_5-Q4_K_M.gguf (with sibling vision/audio/tts dirs)")
    parser.add_argument("--log-file", default=None,
                        help="Optional path to preserve raw llama-omni-server output")
    parser.add_argument("--init-timeout", type=float, default=300.0,
                        help="Timeout for session.init/model load in seconds")
    parser.add_argument("--req-timeout", type=float, default=180.0,
                        help="Timeout for each generation request in seconds")
    parser.add_argument("--reconnect-timeout", type=float, default=90.0,
                        help="Total wait for a new session after disconnect in seconds")
    parser.add_argument("--idle-timeout", type=float, default=0.6,
                        help="Quiet window used to detect stale events in seconds")
    parser.add_argument("--network-isolated", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    enter_isolated_netns(args.network_isolated)

    bin_dir = Path(args.bin_dir).resolve()
    model = Path(args.model).resolve()
    server_bin = bin_dir / "llama-omni-server"
    require(server_bin.is_file(), f"missing server binary: {server_bin}")
    model_root = model.parent
    required = [
        model,
        model_root / "vision" / "MiniCPM-o-4_5-vision-F16.gguf",
        model_root / "audio" / "MiniCPM-o-4_5-audio-F16.gguf",
    ]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        print("SKIP: missing required Omni model files: " + ", ".join(missing),
              file=sys.stderr)
        return 77

    work = Path(tempfile.mkdtemp(prefix="omni-reconnect-"))
    log_path = Path(args.log_file).resolve() if args.log_file else work / "server.log"
    if args.log_file:
        log_path.parent.mkdir(parents=True, exist_ok=True)
    port = find_free_port()

    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("LLAMA_ARG_", "LLAMA_MOE_"))}
    env["TMPDIR"] = str(work)
    env["NO_COLOR"] = "1"
    lib_dirs = [str(bin_dir)]
    sibling_lib = bin_dir.parent / "lib"
    if sibling_lib.is_dir():
        lib_dirs.append(str(sibling_lib))
    if env.get("LD_LIBRARY_PATH"):
        lib_dirs.append(env["LD_LIBRARY_PATH"])
    env["LD_LIBRARY_PATH"] = ":".join(lib_dirs)

    cmd = [
        str(server_bin), "-m", str(model), "--offline",
        "--host", "127.0.0.1", "--port", str(port),
        "-ngl", "0", "-t", "4", "-c", "2048", "-n", "24", "--temp", "0",
    ]
    print(f"[info] server={server_bin} port={port} model={model}")
    log_fp = open(log_path, "wb")
    proc = subprocess.Popen(cmd, cwd=str(work), env=env, stdin=subprocess.DEVNULL,
                            stdout=log_fp, stderr=subprocess.STDOUT,
                            start_new_session=True)
    ws1: MiniWS | None = None
    ws2: MiniWS | None = None
    rc = 1
    try:
        wait_for_health(proc, port, log_path)
        print("[ok] /health ready")

        ws1, created1 = connect_session(port, args.init_timeout)
        sid1 = created1["session_id"]
        print(f"[ok] first session.created sid={sid1}")
        old_sid, old_rid, old_text = first_turn(ws1, sid1, args.req_timeout)
        print(f"[ok] first turn emitted first text delta rid={old_rid} text={old_text!r}")
        ws1.close()
        ws1 = None
        print("[ok] disconnected after first output delta")

        ws2, created2, _attempts = reconnect_session(
            port, old_sid, args.reconnect_timeout, args.init_timeout)
        sid2 = created2["session_id"]
        # No event may arrive on the new session before its first input.
        expect_no_event(ws2, args.idle_timeout, "before second input.append")
        print("[ok] no stale event before second request")

        events = second_turn(ws2, sid2, args.req_timeout)
        joined = validate_second_turn(events, sid2, old_sid, old_rid)
        expect_no_event(ws2, min(args.idle_timeout, 0.4), "after response.done")
        print(f"[ok] second turn event order/non-empty/end marker valid: "
              f"{len(events) - 1} delta(s), text={joined!r}")
        print("[ok] no old-turn residual events or identifiers")

        rc_proc = proc.poll()
        require(rc_proc is None, f"llama-omni-server exited during test rc={rc_proc}")
        print("[ok] server still alive before teardown")
        rc = 0
    except Exception as exc:
        print(f"FAIL: {type(exc).__name__}: {exc}", file=sys.stderr)
        print(f"[info] server log tail ({log_path}):\n{log_tail(log_path)}", file=sys.stderr)
        rc = 1
    finally:
        for ws in (ws1, ws2):
            if ws is not None:
                ws.close()
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, 15)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, 9)
                except ProcessLookupError:
                    pass
                proc.wait(timeout=5)
        log_fp.close()
        print(f"[info] server exit rc={proc.returncode}; log kept at {log_path}")
        if not args.log_file:
            shutil.rmtree(work, ignore_errors=True)
        else:
            shutil.rmtree(work, ignore_errors=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
