"""Emulated telemetry link between the ground program and SITL (scenario link.type: emulated).

A small process sits between the client and SITL's first serial port and passes MAVLink frames on, each
direction with its own delay, jitter and loss, like a serial port behind a Wi-Fi bridge:

    client  <-- tcp 5767 + 10 I -->  LinkEmulator  <-- tcp 5760 + 10 I -->  SITL SERIAL0

  up    FC -> ground (telemetry)          down    ground -> FC (commands)
  delay_s     fixed part                  jitter_s    mean of an exponential part added per frame
  drop_prob   frames lost independently   burst_rate_hz, burst_mean_s    losses in bursts (Poisson / exponential)
  outages     [[t_s, dur_s, up | down | both], ...] in outer-loop time: frames sent in it are lost
  sync_outages   the same, counted from begin(): losses during clock sync and handover
  block_up    ids of telemetry messages that never arrive (a bridge that filters them)
  reorder     false: a frame never overtakes an earlier one (serial port, one socket); true: it may.
              With false one late frame holds up everything behind it, so the delays that result are larger
              than delay_s and jitter_s alone suggest; link.csv and the manifest have them as they were

It passes everything through unchanged until begin(), so boot, takeoff and the parameter checks are not
affected. begin() is called before the clocks are synchronised: the sync and the handover window see the
same delays, jitter and single losses as the flight. Bursts and outages are given in outer-loop time and
need activate(t0) as well. It is a process of its own because its timing must
not depend on the control loop's. Nothing in the client knows about it.

PARAM_SET frames pass untouched: the ground program sets no parameter in flight, so in a run they are the
test's own (gusts, pushes: runner/run.py writes SIM_ parameters over this connection) and no part of the link.

TCP is only the pipe on this computer; a real UDP bridge loses frames where this one drops them on purpose.
"""
from __future__ import annotations

import heapq
import json
import math
import multiprocessing as mp
import select
import socket
import time
from pathlib import Path

import numpy as np

LINK_SEED_TAG = 0x11F1
ATTITUDE, PARAM_SET = 30, 23        # message ids
PORT_OFFSET = 7                     # 5767 + 10 * instance: free next to SITL's 5760 / 5762 / 5763
DIRS = ("up", "down")


def split_frames(buf: bytearray) -> list[bytes]:
    """Complete MAVLink 1 / 2 frames from the head of buf (removed from it); other bytes are passed on
    together with the next frame so that nothing is lost."""
    out, start, i = [], 0, 0
    while i < len(buf):
        m = buf[i]
        if m == 0xFD:
            if len(buf) - i < 12:
                break
            n = 12 + buf[i + 1] + (13 if buf[i + 2] & 1 else 0)
        elif m == 0xFE:
            if len(buf) - i < 8:
                break
            n = 8 + buf[i + 1]
        else:
            i += 1
            continue
        if len(buf) - i < n:
            break
        i += n
        out.append(bytes(buf[start:i]))
        start = i
    del buf[:start]
    return out


def msg_id(frame: bytes) -> int:
    """Message id of a frame as split_frames returns it (-1 if it has leading junk)."""
    if frame[0] == 0xFD:
        return int.from_bytes(frame[7:10], "little")
    return frame[5] if frame[0] == 0xFE else -1


def burst_intervals(cfg: dict, rng, duration_s: float) -> list[tuple[float, float]]:
    out, t = [], 0.0
    if cfg["burst_rate_hz"] > 0:
        while (t := t + rng.exponential(1.0 / cfg["burst_rate_hz"])) < duration_s:
            out.append((t, t + rng.exponential(cfg["burst_mean_s"])))
    return out


class Channel:
    """One direction: decides for each frame when it comes out, or that it does not."""

    def __init__(self, cfg: dict, outages, seed_seq, duration_s: float, reorder: bool, sync_outages=()):
        a, b = seed_seq.spawn(2)
        self.lost_sync = list(sync_outages)
        self.cfg, self.rng, self.reorder = cfg, np.random.default_rng(a), reorder
        self.lost = sorted(burst_intervals(cfg, np.random.default_rng(b), duration_s) + list(outages))
        self.last_out = -math.inf
        self.n = self.dropped = 0

    def release(self, now: float, t_sync: float | None, t_loop: float | None) -> float | None:
        """now: arrival [s]; t_sync: time since begin(), None before it: passed on unchanged; t_loop: outer-loop
        time, None before its start. -> release time, None = lost."""
        if t_sync is None:
            return now
        c = self.cfg
        self.n += 1
        u, j = self.rng.random(), self.rng.exponential(1.0)
        if (u < c["drop_prob"] or any(a <= t_sync < b for a, b in self.lost_sync)
                or (t_loop is not None and any(a <= t_loop < b for a, b in self.lost))):
            self.dropped += 1
            return None
        out = now + c["delay_s"] + c["jitter_s"] * j
        if not self.reorder:
            out = max(out, self.last_out)
            self.last_out = out
        return out


def _serve(cfg: dict, seed: int, duration_s: float, listen: int, target: int, ctl, log_path: str | None):
    srv = socket.socket()
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", listen))
    srv.listen(1)
    ctl.send("ready")
    while not select.select([srv, ctl], [], [], 1.0)[0]:
        pass
    if ctl.poll():                                   # closed before anybody connected
        return
    cli, _ = srv.accept()
    fc = socket.create_connection(("127.0.0.1", target), timeout=30)
    for s in (cli, fc):
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    ss = np.random.SeedSequence([int(seed), LINK_SEED_TAG]).spawn(2)
    ch = {}
    for d, q in zip(DIRS, ss):
        outs, sync = ([(float(o[0]), float(o[0]) + float(o[1])) for o in cfg[k] if o[2] in (d, "both")]
                      for k in ("outages", "sync_outages"))
        ch[d] = Channel(cfg[d], outs, q, duration_s, cfg["reorder"], sync)
    block = {"up": set(cfg["block_up"]), "down": set()}
    src = {"up": fc, "down": cli}
    dst = {"up": cli, "down": fc}
    buf = {d: bytearray() for d in DIRS}
    heap: list = []                                  # (release, n, direction, frame)
    count, t_on, t0, log, running = 0, None, None, [], True
    while running:
        now = time.monotonic()
        while heap and heap[0][0] <= now:
            _, _, d, fr = heapq.heappop(heap)
            try:
                dst[d].sendall(fr)
            except OSError:
                running = False
                break
        wait = max(0.0, min(0.5, heap[0][0] - time.monotonic())) if heap else 0.5
        ready = select.select([fc, cli, ctl], [], [], wait)[0]
        if ctl in ready:
            try:
                cmd = ctl.recv()
            except EOFError:
                break
            if cmd[0] == "begin":
                t_on = time.monotonic()
            elif cmd[0] == "activate":
                t_on, t0 = t_on or time.monotonic(), cmd[1]
            elif cmd[0] == "stop":
                break
        for d in DIRS:
            if src[d] not in ready:
                continue
            try:
                data = src[d].recv(65536)
            except OSError:
                data = b""
            if not data:
                running = False
                break
            now = time.monotonic()
            buf[d] += data
            for fr in split_frames(buf[d]):
                tl = None if t0 is None or now < t0 else now - t0
                ts = None if t_on is None else now - t_on
                out = now if msg_id(fr) == PARAM_SET else ch[d].release(now, ts, tl)
                if ts is not None and msg_id(fr) in block[d]:
                    out = None
                if ts is not None and log_path:
                    log.append((d, "" if tl is None else round(tl, 5), msg_id(fr), None if out is None else round((out - now) * 1e3, 3)))
                if out is not None:
                    count += 1
                    heapq.heappush(heap, (out, count, d, fr))
    for s in (cli, fc, srv):
        s.close()
    stats = {d: {"frames": ch[d].n, "dropped": ch[d].dropped,
                 "lost_intervals": [list(x) for x in ch[d].lost]} for d in DIRS}
    t = np.array([r[1] for r in log if r[0] == "up" and r[1] != "" and r[2] == ATTITUDE])
    stats["up"]["source_gap_max_ms"] = float(np.diff(t).max() * 1e3) if len(t) > 1 else None     # before any loss
    if log_path:
        for d in DIRS:
            dl = np.array([r[3] for r in log if r[0] == d and r[3] is not None])
            if len(dl):
                stats[d].update(delay_p50_ms=float(np.median(dl)), delay_p95_ms=float(np.quantile(dl, 0.95)),
                                delay_max_ms=float(dl.max()))
            fr = ch[d]
            stats[d]["drop_frac"] = fr.dropped / fr.n if fr.n else 0.0
        Path(log_path).write_text("dir,t,msg_id,delay_ms\n" + "".join(
            f"{a},{b},{c},{'' if e is None else e}\n" for a, b, c, e in log))
    try:
        ctl.send(json.dumps(stats))
    except OSError:
        pass


class LinkEmulator:
    def __init__(self, cfg: dict, seed: int, duration_s: float, fc_port: int, log_path=None):
        self.port = fc_port + PORT_OFFSET
        ctx = mp.get_context("fork")
        self.ctl, child = ctx.Pipe()
        self.proc = ctx.Process(target=_serve, daemon=True, args=(
            cfg, seed, duration_s, self.port, fc_port, child, str(log_path) if log_path else None))
        self.stats: dict | None = None

    @property
    def connection(self) -> str:
        return f"tcp:127.0.0.1:{self.port}"

    def start(self) -> "LinkEmulator":
        self.proc.start()
        if not self.ctl.poll(10) or self.ctl.recv() != "ready":
            raise RuntimeError("link emulator did not start")
        return self

    def begin(self) -> None:
        """Delays, jitter and single losses apply from now on."""
        self.ctl.send(("begin",))

    def activate(self, t0_s: float) -> None:
        """t0_s (time.monotonic()) is outer-loop time 0: bursts and outages count from it."""
        self.ctl.send(("activate", t0_s))

    def close(self) -> dict | None:
        if self.proc.is_alive():
            try:
                self.ctl.send(("stop",))
            except OSError:
                pass
        try:
            if self.ctl.poll(5):
                self.stats = json.loads(self.ctl.recv())
        except (EOFError, OSError, ValueError):
            pass
        self.proc.join(timeout=3)
        if self.proc.is_alive():
            self.proc.terminate()
        return self.stats
