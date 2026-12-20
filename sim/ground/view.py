"""The page that shows a session while it runs, and a recorded one afterwards: http://127.0.0.1:<port>

The same scheme as tools/live_server.py: a small web server in this process hands JSON messages to the page
(ground/view.html with analysis/three.min.js, nothing from the internet) as server-sent events; a page that
opens later first gets what has happened so far. The page's buttons come back as short texts (core.COMMANDS),
which change what is computed and recorded here and never reach the vehicle. Only this computer can open it.
"""
from __future__ import annotations

import json
import queue
import sys
import threading
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import SIM

PAGE = Path(__file__).with_name("view.html")
THREE_JS = SIM / "analysis/three.min.js"
KEEP = 60_000                      # samples and link numbers kept for pages that open later: about half an hour
ALWAYS = ("hello", "ev", "plan")   # kept from the start on: settings, events, the task's curve


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = sys.platform != "win32"         # there it lets a second program open the same port unnoticed


class View:
    def __init__(self, port: int, history=None):
        """history: the messages of a recorded session, all kept; None: live."""
        self.lock = threading.Lock()
        self.head: list[bytes] = []                       # of the kinds ALWAYS
        self.tail: deque = deque(maxlen=KEEP if history is None else None)
        self.clients: set[queue.Queue] = set()
        self.commands: queue.SimpleQueue = queue.SimpleQueue()
        for m in history or ():
            self.publish(m)
        handler = type("Handler", (_Handler,), {"view": self})
        self.httpd = _Server(("127.0.0.1", port), handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_port}"
        threading.Thread(target=self.httpd.serve_forever, name="view", daemon=True).start()

    def publish(self, msg: dict) -> None:
        raw = json.dumps(msg, separators=(",", ":"), default=str).encode()
        with self.lock:
            (self.head if msg["k"] in ALWAYS else self.tail).append(raw)
            for q in list(self.clients):
                try:
                    q.put_nowait(raw)
                except queue.Full:                        # a page that does not read is let go; it comes back
                    self.clients.discard(q)

    def take_commands(self) -> list[str]:
        out = []
        while not self.commands.empty():
            out.append(self.commands.get())
        return out

    def join(self) -> tuple[list[bytes], queue.Queue]:
        q: queue.Queue = queue.Queue(maxsize=5_000)
        with self.lock:
            self.clients.add(q)
            return self.head + list(self.tail), q

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


class _Handler(BaseHTTPRequestHandler):
    view: View

    def log_message(self, *a):
        pass

    def _send(self, body: bytes, ctype: str, code: int = 200) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):   # noqa: N802
        try:
            path = self.path.split("?", 1)[0]
            if path == "/":
                self._send(PAGE.read_bytes(), "text/html; charset=utf-8")
            elif path == "/three.min.js":
                self._send(THREE_JS.read_bytes(), "text/javascript; charset=utf-8")
            elif path == "/stream":
                self._stream()
            else:
                self._send(b"not found", "text/plain", 404)
        except OSError:
            pass

    def do_POST(self):   # noqa: N802
        n = int(self.headers.get("Content-Length") or 0)
        # the extra header cannot be sent by a page of another origin without this server's consent
        if self.path != "/command" or self.headers.get("X-Ground") != "1" or not 0 < n < 500:
            return self._send(b"refused", "text/plain", 403)
        self.view.commands.put(self.rfile.read(n).decode("utf-8", "replace").strip())
        self._send(b"ok", "text/plain")

    def _stream(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        backlog, q = self.view.join()
        try:
            self.wfile.write(b"retry: 1000\n\nevent: reset\ndata: 0\n\n" + b"".join(b"data: " + r + b"\n\n" for r in backlog)
                             + b"event: ready\ndata: 0\n\n")
            self.wfile.flush()
            while q in self.view.clients:
                try:
                    out = [q.get(timeout=5)]
                except queue.Empty:
                    self.wfile.write(b": still here\n\n")
                    self.wfile.flush()
                    continue
                while not q.empty() and len(out) < 200:
                    out.append(q.get_nowait())
                self.wfile.write(b"".join(b"data: " + r + b"\n\n" for r in out))
                self.wfile.flush()
        finally:
            with self.view.lock:
                self.view.clients.discard(q)
