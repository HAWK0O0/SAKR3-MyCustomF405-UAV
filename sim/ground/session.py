"""One recorded session = one folder.

  session.json      the manifest: program, resolved settings, start, what was sent, laws, clock, counts
  ticks.csv.gz      one line per control step: the columns of client/pipeline.Tick.row (as in the rows.csv.gz of
                    a simulated flight), then phase, law, shadow_<law>_{roll,pitch,yaw,thrust}, late_ms, client_us
  fc.jsonl.gz       [rx_ms, kind, fields]     every telemetry message as received; kind LINK: our count of lost ones
  mocap.jsonl.gz    [rx_ms, frame]            every mocap frame as received, usable or not
  events.jsonl      [ground_ms, kind, text]   requests of the user (kind command), phases, modes, limits, warnings

All times are the ground clock (ms, monotonic, arbitrary origin); session.json has its UTC time. Numbers are
written so that reading them gives the same bits. `t` in ticks.csv.gz counts from the start of the session.

A crash or a power cut costs at most the last FLUSH_S seconds: a .gz file is a chain of complete gzip
members, one per flush and each written with one call, which every gzip reader takes as one file. A member
that was cut off is skipped by read().
"""
from __future__ import annotations

import csv
import datetime as dt
import errno
import gzip
import hashlib
import io
import json
import math
import os
import platform
import queue
import subprocess
import sys
import threading
import time
import zlib
from pathlib import Path

from . import SIM, VERSION
from .core import TEXT_COLUMNS

FORMAT = 1
FLUSH_S = 0.5
# written in this order: whatever moment the program is killed at, a step is never there without its inputs
FILES = {"events": "events.jsonl", "fc": "fc.jsonl.gz", "mocap": "mocap.jsonl.gz", "ticks": "ticks.csv.gz"}
BOOL_COLUMNS = ("clamped", "sent", "fault")


def program_info() -> dict:
    h = hashlib.sha256()
    for d in ("ground", "client"):
        for p in sorted((SIM / d).glob("*.py")):
            h.update(p.name.encode() + p.read_bytes().replace(b"\r\n", b"\n"))
    try:
        git = subprocess.run(["git", "-C", str(SIM), "describe", "--always", "--dirty"], capture_output=True,
                             text=True, timeout=5).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        git = None
    return {"version": VERSION, "source_sha256": h.hexdigest(), "git": git, "python": platform.python_version(),
            "platform": platform.platform()}


def _line(obj) -> str:
    return json.dumps(obj, separators=(",", ":")) + "\n"


class SessionWriter:
    """tick(), fc(), mocap() and event() only queue; a thread formats, compresses and writes. A full disk or any
    other error stops the recording for good, sets `error` and never reaches the control loop."""

    def __init__(self, folder: Path, manifest: dict):
        self.dir = Path(folder)
        self.dir.mkdir(parents=True, exist_ok=False)
        self.manifest = {"format": FORMAT, "program": program_info(), "closed": False,
                         "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds"), **manifest}
        self._save_manifest()
        self.error: str | None = None
        self.counts = dict.fromkeys(FILES, 0)
        self.columns: list[str] | None = None
        self._q: queue.SimpleQueue = queue.SimpleQueue()
        self._f = {k: open(self.dir / name, "ab", buffering=0) for k, name in FILES.items()}
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="session writer", daemon=True)
        self._thread.start()

    def _save_manifest(self) -> None:
        tmp = self.dir / "session.json.tmp"
        tmp.write_bytes(json.dumps(self.manifest, indent=1, default=str).encode())
        os.replace(tmp, self.dir / "session.json")

    def _put(self, kind: str, obj) -> None:
        if self.error is None:
            self._q.put((kind, obj))

    def tick(self, row: dict) -> None:
        self._put("ticks", row)

    def fc(self, rx_ms: float, kind: str, fields: dict) -> None:
        self._put("fc", [rx_ms, kind, fields])

    def mocap(self, raw, rx_ms: float) -> None:
        self._put("mocap", [rx_ms, raw])

    def event(self, ground_ms: float, kind: str, text: str) -> None:
        self._put("events", [ground_ms, kind, text])

    # ---- the thread
    def _run(self) -> None:
        while not self._stop.wait(FLUSH_S):
            self._flush()
        self._flush()

    def _flush(self) -> None:
        if self.error:
            return
        try:
            items = {k: [] for k in FILES}
            while True:
                try:
                    k, obj = self._q.get_nowait()
                except queue.Empty:
                    break
                items[k].append(obj)
            for k, objs in items.items():
                if not objs:
                    continue
                text = self._csv(objs) if k == "ticks" else "".join(map(_line, objs))
                raw = text.encode() if k == "events" else gzip.compress(text.encode(), 5)
                if self._f[k].write(raw) != len(raw):     # a disk that gets full takes a part and says nothing
                    raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
                os.fsync(self._f[k].fileno())
                self.counts[k] += len(objs)
        except Exception as e:                            # noqa: BLE001 - reported, the program goes on
            self.error = f"{type(e).__name__}: {e}"

    def _csv(self, rows: list[dict]) -> str:
        buf = io.StringIO()
        w = csv.writer(buf, lineterminator="\n")
        if self.columns is None:
            self.columns = list(rows[0])
            w.writerow(self.columns)
        for r in rows:                                    # numpy's floats are written like python's
            w.writerow([float(v) if isinstance(v, float) else v for v in map(r.__getitem__, self.columns)])
        return buf.getvalue()

    def close(self, **more) -> None:
        self._stop.set()
        self._thread.join(timeout=10)
        for f in self._f.values():
            f.close()
        self.manifest.update(closed=self.error is None, write_error=self.error, counts=self.counts,
                             ended_utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds"), **more)
        try:
            self._save_manifest()
        except OSError as e:                              # no space for it either: the one of the start stays
            self.error = self.error or f"{type(e).__name__}: {e}"


# ---------------------------------------------------------------- reading
def gunzip(path: Path) -> tuple[str, bool]:
    """(text of every complete line, True if the end of the file was damaged)."""
    data, out, bad = path.read_bytes(), [], False
    while data:
        d = zlib.decompressobj(wbits=31)
        try:
            out.append(d.decompress(data))
        except zlib.error:
            bad = True
            break
        if not d.eof:
            bad = True
            break
        data = d.unused_data
    text = b"".join(out).decode("utf-8", "replace")
    return text[:text.rfind("\n") + 1], bad


def _value(col: str, s: str):
    if col in TEXT_COLUMNS:
        return s
    if col in BOOL_COLUMNS:
        return s == "True"
    return float(s) if s else math.nan


def read(folder: str | Path) -> dict:
    """{"dir", "manifest", "ticks": [row dict], "fc": [[rx, kind, fields]], "mocap": [[rx, frame]],
    "events": [[ms, kind, text]], "damaged": [names of files with a cut end]}"""
    d = Path(folder)
    if not (d / "session.json").is_file():
        raise FileNotFoundError(f"{d} is not a session folder (no session.json)")
    out = {"dir": d, "manifest": json.loads((d / "session.json").read_text(encoding="utf-8")), "damaged": []}
    for k, name in FILES.items():
        p = d / name
        if not p.exists():
            text, bad = "", True
        elif k == "events":
            text = p.read_text(encoding="utf-8")
            text, bad = text[:text.rfind("\n") + 1], not text.endswith("\n") and bool(text)
        else:
            text, bad = gunzip(p)
        if bad:
            out["damaged"].append(name)
        if k == "ticks":
            rows = csv.reader(io.StringIO(text))
            head = next(rows, [])
            out[k] = [{c: _value(c, v) for c, v in zip(head, r)} for r in rows if len(r) == len(head)]
        else:
            out[k] = [json.loads(x) for x in text.splitlines()]
    return out


def new_folder(root: Path, mode: str) -> Path:
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    d, i = root / f"{stamp}_{mode}", 1
    while d.exists():
        i += 1
        d = root / f"{stamp}_{mode}_{i}"
    return d


def anchor(now_ms: float) -> dict:
    """Ties the ground clock to the calendar."""
    return {"ground_ms": now_ms, "utc": dt.datetime.fromtimestamp(time.time(), dt.timezone.utc).isoformat(timespec="milliseconds"),
            "argv": sys.argv[1:]}
