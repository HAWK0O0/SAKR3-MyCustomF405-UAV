"""Live view server: the page that shows a flight while it is flown.

    python tools/live_server.py [--http 8770] [--udp 14650] [--bind 127.0.0.1]

Open the address it prints (http://localhost:8770) in a browser, then fly with
`python runner/fly_live.py <scenario>`. The server stays up between flights; the page follows the
flight that started last.

It receives the datagrams of runner/fly_live.py (one JSON object each, see there) on UDP and hands them
to the page as server-sent events. The page is the replay viewer (analysis/replay_viewer.html) in its
live mode: this server answers the viewer's index.js with `window.REPLAY_LIVE`. A page that opens during
a flight first gets everything of that flight so far. When the flight is analysed, /final serves the run
as exported for the viewer and the page becomes its replay.

Only the standard library; nothing here is part of a flight or of its analysis.
"""
from __future__ import annotations

import argparse
import json
import queue
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

SIM = Path(__file__).resolve().parents[1]
if str(SIM) not in sys.path:
    sys.path.insert(0, str(SIM))

from sitl_runner import RUNS_ROOT  # noqa: E402

VIEWER = SIM / "analysis/replay_viewer.html"
THREE_JS = SIM / "analysis/three.min.js"
STALE_S = 5.0            # a session that has been silent this long gives way to any other
HISTORY_MAX = 400_000    # messages kept for pages that open later (25 per second of flight)


class Hub:
    """The flight being shown: its messages so far, and the pages listening."""

    def __init__(self):
        self.lock = threading.Lock()
        self.sid, self.started, self.last_rx = None, 0.0, 0.0
        self.history: list[bytes] = []
        self.have_hand = self.done = False
        self.events: set[bytes] = set()
        self.final: Path | None = None
        self.clients: set[queue.Queue] = set()

    def feed(self, raw: bytes):
        try:
            msg = json.loads(raw)
            k, sid = msg["k"], msg["sid"]
        except (ValueError, KeyError, TypeError):
            return
        now = time.monotonic()
        with self.lock:
            if k == "start":
                if sid == self.sid:
                    self.last_rx = now
                    return                                    # the periodic copy
                wall = float(msg.get("wall") or 0)
                if not (self.sid is None or self.done or now - self.last_rx > STALE_S or wall > self.started):
                    return                                    # an older flight still talking: keep the newer one
                self.sid, self.started = sid, wall
                self.history, self.have_hand, self.done, self.final = [], False, False, None
                self.events = set()
                print(f"flight {msg.get('batch')}/{msg.get('run_id')}", flush=True)
            elif sid != self.sid:
                return
            elif k == "hand":
                if self.have_hand:
                    return
                self.have_hand = True
            elif k == "ev":
                if raw in self.events:
                    return                                    # the periodic copy
                self.events.add(raw)
            elif k == "done":
                self.done = True
                self.final = self._final_path(msg.get("file"))
            self.last_rx = now
            if len(self.history) < HISTORY_MAX:
                self.history.append(raw)
            for q in list(self.clients):
                try:
                    q.put_nowait(raw)
                except queue.Full:                            # a page that does not read: let it reconnect
                    self.clients.discard(q)
                    self._close(q)

    @staticmethod
    def _close(q: queue.Queue):
        try:
            while True:
                q.get_nowait()
        except queue.Empty:
            q.put_nowait(None)

    @staticmethod
    def _final_path(file) -> Path | None:
        """Only a run's own export, inside the runs folder."""
        try:
            p = Path(file).resolve()
            return p if p.name == "replay_live.json" and p.is_relative_to(RUNS_ROOT.resolve()) and p.is_file() else None
        except (TypeError, OSError, ValueError):
            return None

    def join(self) -> tuple[list[bytes], queue.Queue]:
        q: queue.Queue = queue.Queue(maxsize=20_000)
        with self.lock:
            self.clients.add(q)
            return list(self.history), q

    def leave(self, q: queue.Queue):
        with self.lock:
            self.clients.discard(q)


HUB = Hub()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):          # quiet: one line per flight is printed by the hub
        pass

    def _send(self, body: bytes, ctype: str, code: int = 200):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):   # noqa: N802
        path = self.path.split("?", 1)[0]
        try:
            if path in ("/", "/index.html"):
                self._send(VIEWER.read_bytes(), "text/html; charset=utf-8")
            elif path == "/three.min.js":
                self._send(THREE_JS.read_bytes(), "text/javascript; charset=utf-8")
            elif path == "/index.js":
                self._send(b'window.REPLAY_LIVE = {"stream": "stream"};\n', "text/javascript; charset=utf-8")
            elif path == "/final":
                with HUB.lock:
                    f = HUB.final
                if f is None:
                    self._send(b"{}", "application/json", 404)
                else:
                    self._send(f.read_bytes(), "application/json; charset=utf-8")
            elif path == "/stream":
                self._stream()
            else:
                self._send(b"not found", "text/plain", 404)
        except (BrokenPipeError, ConnectionError, OSError):
            pass

    def _stream(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        backlog, q = HUB.join()
        try:
            self.wfile.write(b"retry: 1000\n\n" + b"".join(b"data: " + raw + b"\n\n" for raw in backlog))
            self.wfile.flush()
            while True:
                try:
                    raw = q.get(timeout=10)
                except queue.Empty:
                    self.wfile.write(b": still here\n\n")
                    self.wfile.flush()
                    continue
                if raw is None:
                    return
                out = [raw]
                try:
                    while len(out) < 500:
                        nxt = q.get_nowait()
                        if nxt is None:
                            return
                        out.append(nxt)
                except queue.Empty:
                    pass
                self.wfile.write(b"".join(b"data: " + r + b"\n\n" for r in out))
                self.wfile.flush()
        finally:
            HUB.leave(q)


def udp_loop(sock: socket.socket):
    while True:
        try:
            raw, _ = sock.recvfrom(65535)
        except OSError:
            return
        HUB.feed(raw)


def main() -> int:
    ap = argparse.ArgumentParser(description="live view of flights flown with runner/fly_live.py")
    ap.add_argument("--http", type=int, default=8770, help="port of the page")
    ap.add_argument("--udp", type=int, default=14650, help="port the flights send to")
    ap.add_argument("--bind", default="127.0.0.1", help="address to listen on (this computer only by default)")
    a = ap.parse_args()
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 << 20)
    sock.bind((a.bind, a.udp))
    threading.Thread(target=udp_loop, args=(sock,), daemon=True).start()
    httpd = ThreadingHTTPServer((a.bind, a.http), Handler)
    httpd.daemon_threads = True
    print(f"live view: http://localhost:{a.http}   (flights send to udp {a.bind}:{a.udp})", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        sock.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
