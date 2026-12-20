"""Motion-capture frames from the network to samples of the outer loop's state.

    source (UDP, simulated, replay)  ->  MocapInput  ->  client/state_source.MocapState

MocapInput is a MocapStream (state_source.py). feed() takes one frame as it was received; everything that
decides whether and as what it is used happens there, as a function of the frames and their receive times
only, so a recorded session gives the same samples again.

The frame on the wire is one JSON object per line (a UDP datagram may hold several lines). It is written by
a small bridge next to the mocap SDK (ground/bridge_nokov.py). The unit and the order of the quaternion are
part of the field's name, so they cannot be mixed up:

    {"frame": 1234, "t_ms": 45210.0, "latency_ms": 6.2, "id": 1, "name": "SAKR3", "tracked": true,
     "pos_mm": [12.1, -3.4, 998.0], "quat_xyzw": [0, 0, 0.02, 0.9998], "vel_mm_s": [1.0, 0.0, -2.0]}

  frame       number of the frame, counted by the mocap system (optional, but losses are invisible without it)
  t_ms        the frame's time on the mocap system's clock, any origin (needed for clock: source)
  latency_ms  capture -> sent, as the system reports it
  id / name   the rigid body;  tracked: false when the system says it has lost it
  pos_mm | pos_m, quat_wxyz | quat_xyzw, vel_mm_s | vel_m_s (velocity optional); null counts as NaN

Frame of the outer loop: x forward, y right, z down, seen from above yaw turns clockwise. From a Z-up mocap
frame that is (x, -y, -z) and, for the rotation, (w, x, -y, -z) (`axes`). A proper rotation A of the axes
takes the quaternion's vector part along: q' = (w, A v), because A R A^T turns by the same angle about A v.
It assumes what mocap software does when a rigid body is created: its own axes are the mocap axes at that
moment, so a body created level with the nose along +X reads as yaw 0. Any other nose direction at creation
goes into body_yaw_deg.

Time. All samples are stamped with their capture time on the ground clock, in one of two ways (`clock`):
  source   the frame's own time t_ms plus the smallest (receive time - latency - t_ms) of the last 10 s
           (client/clock.OffsetFilter). Keeps the even spacing of the cameras, whenever the frames arrive. Needs
           a t_ms that marks the capture, in ms. Never later than `latency` would say. Frames without t_ms: as
           below. A t_ms in a coarser unit (s) makes the samples look old, which stops a law; in a finer one
           (us, 100 ns) every stamp silently becomes what `latency` says. Both are noticed: the source's clock
           has to run as fast as the ground clock (`clock_rate`, counted as `clock_off` if it does not)
  latency  receive time - reported latency - transport_ms. Every delay on the way that is not reported moves the
           stamp, and with it the velocity, which is a difference of positions: a frame 1 ms late at 0.7 m/s and
           a 10 Hz low-pass is a velocity error of 0.04 m/s. Frames read in one go after a pause get nearly the
           same stamp; only the newest of them is used (min_step_ms, counted as `bunched`)
"""
from __future__ import annotations

import json
import math
import socket
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .clock import OffsetFilter
from .state_source import MocapSample, wrap_pi
from .telemetry import quat_to_euler

REJECTS = ("bad_packet", "other_body", "duplicate", "out_of_order", "untracked", "nan", "zero", "bad_quat",
           "frozen", "out_of_range")          # why a frame was not used; one count each
CLOCKS = ("latency", "source")
RATE_MS, RATE_TOL = 5_000.0, 0.01              # the source's clock is compared over this long; off by more: not in ms
DEFAULTS = {                                   # every key ground/site.yaml may set, with a neutral value
    "body_id": None, "axes": ["x", "-y", "-z"], "origin_m": [0.0, 0.0, 0.0], "body_yaw_deg": 0.0,
    "marker_to_centre_m": [0.0, 0.0, 0.0], "clock": "latency", "default_latency_ms": 0.0, "transport_ms": 0.0,
    "max_abs_m": 20.0, "frozen_frames": 10, "reset_frames": 200, "min_step_ms": 1.0,
}


# ---------------------------------------------------------------- one frame
@dataclass
class MocapFrame:
    rx_ms: float                          # receive time, ground clock
    frame: int | None                     # number given by the source
    src_ms: float | None                  # the source's own time
    latency_ms: float | None              # capture -> sent, reported by the source
    body: int | str | None
    name: str | None
    pos: tuple[float, float, float]       # [m], mocap axes
    quat: tuple[float, float, float, float]   # w, x, y, z: body -> mocap axes
    tracked: bool
    vel: tuple[float, float, float] | None = None   # [m/s], mocap axes


def _vec(v, n: int, scale: float = 1.0) -> tuple:
    if not isinstance(v, (list, tuple)) or len(v) != n:
        raise ValueError(f"expected {n} numbers, got {v!r}")
    return tuple(math.nan if a is None else float(a) * scale for a in v)


def _one_of(raw: dict, names: dict, what: str, required: bool = True):
    have = [k for k in names if k in raw]
    if len(have) > 1 or (required and not have):
        raise ValueError(f"{what}: exactly one of {sorted(names)} needed")
    return (raw[have[0]], names[have[0]]) if have else (None, None)


def parse_frame(raw: dict, rx_ms: float) -> MocapFrame:
    """A received JSON object as a MocapFrame; ValueError / TypeError if it is not one."""
    if not isinstance(raw, dict):
        raise ValueError("not a JSON object")
    if not isinstance(raw.get("id"), (int, str, type(None))):
        raise ValueError(f"id {raw['id']!r}: a number or a text expected")
    pos, scale = _one_of(raw, {"pos_mm": 1e-3, "pos_m": 1.0}, "position")
    quat, order = _one_of(raw, {"quat_wxyz": (0, 1, 2, 3), "quat_xyzw": (3, 0, 1, 2)}, "quaternion")
    vel, vscale = _one_of(raw, {"vel_mm_s": 1e-3, "vel_m_s": 1.0}, "velocity", required=False)
    q = _vec(quat, 4)
    num = lambda k: v if raw.get(k) is not None and math.isfinite(v := float(raw[k])) else None      # noqa: E731 - NaN: not known
    return MocapFrame(rx_ms, None if raw.get("frame") is None else int(raw["frame"]), num("t_ms"),
                      num("latency_ms"), raw.get("id"), raw.get("name"), _vec(pos, 3, scale),
                      tuple(q[i] for i in order), bool(raw.get("tracked", True)),
                      None if vel is None else _vec(vel, 3, vscale))


# ---------------------------------------------------------------- axes
def quat_mul(a, b) -> tuple:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return (w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2)


def quat_rotate(q, v) -> tuple:
    """R(q) v."""
    w, x, y, z = q
    tx, ty, tz = 2 * (y * v[2] - z * v[1]), 2 * (z * v[0] - x * v[2]), 2 * (x * v[1] - y * v[0])
    return (v[0] + w * tx + y * tz - z * ty, v[1] + w * ty + z * tx - x * tz, v[2] + w * tz + x * ty - y * tx)


def euler_to_quat(roll: float, pitch: float, yaw: float) -> tuple:
    cr, sr, cp, sp = math.cos(roll / 2), math.sin(roll / 2), math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return (cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy)


class FrameMap:
    """Mocap axes -> outer loop's frame, and the marker body -> the vehicle.

    axes                 the loop's x, y, z in terms of mocap axes, e.g. ["x", "-y", "-z"] (Z up) or
                         ["x", "z", "-y"] (Y up). A mirrored set is refused
    origin_m             the loop's origin in mocap coordinates [m]
    body_yaw_deg         heading of the vehicle's nose relative to the rigid body's x axis, clockwise seen
                         from above (nose along mocap +Y when the body was created: -90)
    marker_to_centre_m   from the rigid body's centre to the vehicle's centre, in vehicle axes
                         (forward, right, down) [m]
    """

    def __init__(self, axes=("x", "-y", "-z"), origin_m=(0.0, 0.0, 0.0), body_yaw_deg: float = 0.0,
                 marker_to_centre_m=(0.0, 0.0, 0.0)):
        a = [[0] * 3 for _ in range(3)]
        for i, s in enumerate(axes):
            s = str(s).strip().lower()
            sign, name = (-1, s[1:]) if s.startswith("-") else (1, s.lstrip("+"))
            if name not in ("x", "y", "z"):
                raise ValueError(f"mocap axes {list(axes)}: {s!r} is not one of x, y, z, -x, -y, -z")
            a[i]["xyz".index(name)] = sign
        if len(axes) != 3 or round(np.linalg.det(np.array(a, float))) != 1:
            raise ValueError(f"mocap axes {list(axes)} are not a rotation: an axis is used twice, or the set is "
                             "mirrored (left-handed)")
        self.pick = [next((j, row[j]) for j in range(3) if row[j]) for row in a]     # (mocap axis, sign) per loop axis
        self.origin = tuple(float(v) for v in origin_m)
        self.q_yaw = euler_to_quat(0.0, 0.0, math.radians(body_yaw_deg))
        self.lever = tuple(float(v) for v in marker_to_centre_m)

    def vector(self, v) -> tuple:
        return tuple(s * v[j] for j, s in self.pick)

    def inverse(self, v) -> tuple:
        out = [0.0, 0.0, 0.0]
        for (j, s), x in zip(self.pick, v):
            out[j] = s * x
        return tuple(out)

    def pose(self, pos, quat) -> tuple[tuple, tuple]:
        """(position of the vehicle's centre, its quaternion), loop frame."""
        q = quat_mul((quat[0], *self.vector(quat[1:])), self.q_yaw)
        p = self.vector(tuple(a - b for a, b in zip(pos, self.origin)))
        return tuple(a + b for a, b in zip(p, quat_rotate(q, self.lever))), q

    def raw(self, pos, quat) -> tuple[tuple, tuple]:
        """The inverse of pose(): what the mocap system would report (simulated source, SITL bridge)."""
        p = tuple(a - b for a, b in zip(pos, quat_rotate(quat, self.lever)))
        w, x, y, z = quat_mul(quat, (self.q_yaw[0], 0.0, 0.0, -self.q_yaw[3]))
        return tuple(a + b for a, b in zip(self.inverse(p), self.origin)), (w, *self.inverse((x, y, z)))


# ---------------------------------------------------------------- the stream
class MocapInput:
    """Frames in, usable samples out. cfg: see DEFAULTS; source: something with read(now_ms) (below), or None
    if the caller feeds it. on_frame(raw, rx_ms): called for every frame before it is judged (recorder).

    Not used, but counted: frames that cannot be read, of other bodies, repeated, older than one already
    used, marked as lost by the system, with NaN, at exactly (0, 0, 0), without a unit quaternion, further
    away than max_abs_m (mm taken for m), and frames whose pose repeats bit by bit (a system that keeps
    sending the last pose of a lost body: measured poses never repeat). Frame numbers that fall back by more
    than reset_frames, a source time that falls back by more than a second, or a run of frames that are all
    older mean that the source was restarted: its sequence and clock are then learnt anew (`source_resets`)."""

    OLDER_RUN = 10                      # this many older frames in a row are a restart, not late packets

    def __init__(self, cfg: dict | None = None, source=None, on_frame=None):
        unknown = set(cfg or {}) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"unknown mocap input settings {sorted(unknown)}")
        c = self.cfg = {**DEFAULTS, **(cfg or {})}
        if c["clock"] not in CLOCKS:
            raise ValueError(f"mocap clock {c['clock']!r} not in {CLOCKS}")
        self.map = FrameMap(c["axes"], c["origin_m"], c["body_yaw_deg"], c["marker_to_centre_m"])
        self.source, self.on_frame = source, on_frame
        self.fault: str | None = None
        self.count: dict[str, int] = defaultdict(int)     # received, used, lost, source_resets, no_latency, no_number, bunched, clock_off + REJECTS
        self.body = c["body_id"]                          # None: the first tracked body is taken and kept
        self.bodies: dict = {}                            # every id seen -> name
        self.filter = OffsetFilter()
        self.clock_rate: float | None = None              # speed of the source's clock, 1 = the ground clock's; None: not known yet
        self._rate: tuple | None = None                   # (start, smallest rx - t_ms) of this stretch, and of the one before
        self.last: dict | None = None                     # newest used: t_ms, rx_ms, pos, rpy, latency_ms
        self.rx_ms: float | None = None                   # newest frame of our body, used or not
        self.reject: str | None = None                    # why the newest frame of our body was not used
        self._frame: int | None = None
        self._src: float | None = None
        self._older = 0
        self._pose: tuple | None = None
        self._same = 0
        self._queue: deque = deque()                      # (rx_ms, MocapSample), not asked for yet
        self._given_ms = -math.inf                        # capture time of the newest one given out

    # ---- input
    def feed(self, raw, rx_ms: float) -> MocapSample | None:
        """One frame as received (dict, or JSON text); the sample if it is used."""
        self.count["received"] += 1
        if self.on_frame:
            self.on_frame(raw, rx_ms)
        try:
            if isinstance(raw, (str, bytes)):
                raw = json.loads(raw)
            fr = parse_frame(raw, rx_ms)
        except (ValueError, TypeError, KeyError, OverflowError, RecursionError):
            self.count["bad_packet"] += 1
            return None
        if fr.body is not None:
            self.bodies.setdefault(fr.body, fr.name)
        if self.body is None and fr.tracked:
            self.body = fr.body
        if fr.body != self.body:
            self.count["other_body"] += 1
            return None
        self.rx_ms = rx_ms
        why = self._sequence(fr) or self._unusable(fr)
        self.reject = why
        if why:
            self.count[why] += 1
            return None
        return self._use(fr)

    def _sequence(self, fr: MocapFrame) -> str | None:
        """Repeated or old? Counts lost frames and notices a restarted source."""
        new, last = (fr.frame, self._frame) if fr.frame is not None else (fr.src_ms, self._src)
        if new is not None and last is not None and new <= last:
            back = fr.src_ms is not None and self._src is not None and self._src - fr.src_ms > 1_000.0
            far = fr.frame is not None and last - new > self.cfg["reset_frames"]
            self._older = self._older + 1 if new < last else 0
            if not (back or far or self._older >= self.OLDER_RUN):
                return "duplicate" if new == last else "out_of_order"
            self.count["source_resets"] += 1
            self.filter, self._rate = OffsetFilter(), None
        elif fr.frame is not None and self._frame is not None:
            self.count["lost"] += fr.frame - self._frame - 1
        self._older = 0
        self._frame, self._src = fr.frame, fr.src_ms
        return None

    def _unusable(self, fr: MocapFrame) -> str | None:
        if not fr.tracked:
            return "untracked"
        if not all(map(math.isfinite, (*fr.pos, *fr.quat))):
            return "nan"
        if fr.pos == (0.0, 0.0, 0.0):
            return "zero"
        if not 0.9 < math.hypot(*fr.quat) < 1.1:
            return "bad_quat"
        pose, self._pose = self._pose, (*fr.pos, *fr.quat)
        self._same = self._same + 1 if pose == self._pose else 0
        if self.cfg["frozen_frames"] and self._same >= self.cfg["frozen_frames"]:
            return "frozen"
        if max(map(abs, fr.pos)) > self.cfg["max_abs_m"]:
            return "out_of_range"
        return None

    def _use(self, fr: MocapFrame) -> MocapSample:
        n = math.hypot(*fr.quat)
        pos, q = self.map.pose(fr.pos, tuple(v / n for v in fr.quat))
        rpy = quat_to_euler(q)
        lat = fr.latency_ms
        if lat is None or not 0.0 <= lat < 1_000.0:
            self.count["no_latency"] += 1
            lat = self.cfg["default_latency_ms"]
        sent = fr.rx_ms - lat - self.cfg["transport_ms"]
        t = sent
        if fr.src_ms is not None:
            off = self.filter.update(fr.src_ms, sent)
            self._measure_rate(fr.rx_ms - self.filter.unwrap(fr.src_ms), fr.rx_ms)
            if self.cfg["clock"] == "source":
                t = self.filter.unwrap(fr.src_ms) + off
        smp = MocapSample(t, pos, wrap_pi(rpy[2]), None if fr.vel is None else self.map.vector(fr.vel))
        self.last = {"t_ms": t, "rx_ms": fr.rx_ms, "pos": pos, "rpy": rpy, "latency_ms": fr.latency_ms,
                     "late_ms": sent - (self.filter.unwrap(fr.src_ms) + off) if fr.src_ms is not None else None}
        self.count["used"] += 1
        self.count["no_number"] += fr.frame is None       # losses cannot be seen without it
        step = self.cfg["min_step_ms"]
        if self._queue and abs(t - self._queue[-1][1].t_ms) < step:
            self.count["bunched"] += 1                    # the newer one waited less: its stamp is the better one
            self._queue.pop()
        elif not self._queue and abs(t - self._given_ms) < step:
            self.count["bunched"] += 1
            return smp
        self._queue.append((fr.rx_ms, smp))
        return smp

    def _measure_rate(self, offset: float, rx_ms: float) -> None:
        """The smallest offset belongs to the frame that waited least, so late frames do not matter; between two
        stretches of RATE_MS it moves by what the source's clock gains or loses."""
        start, low, before = self._rate or (rx_ms, offset, None)
        if rx_ms - start < RATE_MS:
            self._rate = (start, min(low, offset), before)
            return
        if before:
            self.clock_rate = 1.0 - (low - before[1]) / (start - before[0])
            self.count["clock_off"] += abs(self.clock_rate - 1.0) > RATE_TOL
        self._rate = (rx_ms, offset, (start, low))

    def pump(self, now_ms: float) -> int:
        """Take in what the source has received by now. Call it as often as possible: a frame is stamped
        when it is read."""
        got = self.source.read(now_ms) if self.source is not None else []
        for rx, raw in got:
            self.feed(raw, rx)
        return len(got)

    # ---- MocapStream
    def begin(self, t0_ms: float) -> None:
        pass

    def poll(self, t_ms: float) -> list[MocapSample]:
        self.pump(t_ms)
        out = []
        while self._queue and self._queue[0][0] <= t_ms:
            out.append(self._queue.popleft()[1])
        if out:
            self._given_ms = out[-1].t_ms
        return out

    def close(self) -> None:
        if self.source is not None:
            self.source.close()

    def stats(self) -> dict:
        n = self.count
        ours = n["received"] - n["bad_packet"] - n["other_body"]
        return {**{k: n[k] for k in ("received", "used", "lost", "source_resets", "no_latency", "no_number", "bunched", "clock_off", *REJECTS)},
                "lost_frac": n["lost"] / (ours + n["lost"]) if ours + n["lost"] else 0.0,
                "clock_rate": self.clock_rate, "body": self.body, "bodies": {str(k): v for k, v in self.bodies.items()}}


# ---------------------------------------------------------------- sources
class FrameSource(Protocol):
    fd: int | None                                        # to wait on, if there is one

    def read(self, now_ms: float) -> list[tuple[float, object]]:
        """(receive time, frame as received) of everything that has arrived by now. Never blocks."""

    def close(self) -> None:
        ...


class UdpSource:
    """JSON lines from a bridge on this computer. clock: the ground clock, in ms. A line that is not JSON is
    passed on as text, so that it is recorded and counted."""

    def __init__(self, port: int, clock, host: str = "127.0.0.1"):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 20)
        self.sock.bind((host, port))
        self.sock.setblocking(False)
        self.fd, self.clock = self.sock.fileno(), clock
        self.address = self.sock.getsockname()

    def read(self, now_ms: float) -> list[tuple[float, object]]:
        out = []
        while True:
            try:
                data = self.sock.recv(65535)
            except (BlockingIOError, ConnectionError):
                return out
            rx = self.clock()
            for line in data.splitlines():
                if line.strip():
                    try:
                        out.append((rx, json.loads(line)))
                    except (ValueError, RecursionError):
                        out.append((rx, line.decode("utf-8", "replace")[:500]))

    def close(self) -> None:
        self.sock.close()


class ReplaySource:
    """Recorded frames [(rx_ms, frame)], given out at their recorded times."""
    fd = None

    def __init__(self, frames):
        self.frames, self.i = list(frames), 0

    def read(self, now_ms: float) -> list[tuple[float, object]]:
        i = self.i
        while self.i < len(self.frames) and self.frames[self.i][0] <= now_ms:
            self.i += 1
        return [tuple(f) for f in self.frames[i:self.i]]

    def close(self) -> None:
        pass


FAULTS = ("lost", "untracked", "nan", "zero", "frozen", "other_body", "jump", "duplicate", "swap", "restart", "garbage")


class SimSource:
    """A simulated mocap system: frames of a moving body at rate_hz with noise, latency and faults.

    pose(t_ms) -> (position, (roll, pitch, yaw)) of the vehicle in the loop frame, ground clock; None before
    it exists. start_ms: first frame. fmap: FrameMap of the receiver, used backwards. delay_ms: capture ->
    sent, reported correctly; jitter_ms: mean of an exponential part that is not reported; drop_prob: single
    frames lost. faults: [(t_s, dur_s, kind, arg)] after start_ms, kinds in FAULTS; jump: arg = (dx, dy, dz)
    [m]; restart: the frame number and the source's clock start again (dur ignored)."""
    fd = None

    def __init__(self, pose, start_ms: float, fmap: FrameMap, *, rate_hz: float = 100.0, delay_ms: float = 10.0,
                 jitter_ms: float = 0.0, drop_prob: float = 0.0, noise_m: float = 0.0005, noise_deg: float = 0.1,
                 faults=(), body_id: int = 1, name: str = "SAKR3", seed: int = 1):
        bad = [f for f in faults if f[2] not in FAULTS]
        if bad:
            raise ValueError(f"unknown mocap fault {bad[0][2]!r}, have {FAULTS}")
        self.pose, self.start, self.fmap, self.period = pose, start_ms, fmap, 1e3 / rate_hz
        self.delay, self.jitter, self.drop = delay_ms, jitter_ms, drop_prob
        self.noise_m, self.noise_rad = noise_m, math.radians(noise_deg)
        self.faults, self.body, self.name = list(faults), body_id, name
        self.rng = np.random.default_rng([seed, 0x40CA])
        self.k, self.k0, self._last_rx, self._held, self._frozen = 0, 0, -math.inf, None, None
        self._restarted: set = set()
        self._out: deque = deque()

    def _make(self, t: float) -> None:
        active = {f[2]: f for f in self.faults if f[0] <= (t - self.start) / 1e3 < f[0] + f[1]}
        for i, f in enumerate(self.faults):
            if f[2] == "restart" and i not in self._restarted and (t - self.start) / 1e3 >= f[0]:
                self._restarted.add(i)
                self.k0 = self.k
        z, lost, wait = self.rng.standard_normal(6), self.rng.random() < self.drop, self.rng.exponential(1.0)
        got = self.pose(t)
        if got is None or lost or "lost" in active:
            return
        pos = [p + self.noise_m * v for p, v in zip(got[0], z[:3])]
        if "jump" in active:
            pos = [p + d for p, d in zip(pos, active["jump"][3])]
        p, q = self.fmap.raw(pos, euler_to_quat(*(a + self.noise_rad * v for a, v in zip(got[1], z[3:]))))
        if "frozen" in active:
            p, q = self._frozen = self._frozen or (p, q)
        else:
            self._frozen = None
        raw = {"frame": self.k - self.k0 + 1, "t_ms": round((self.k - self.k0) * self.period + 5_000.0, 3),
               "latency_ms": self.delay, "id": self.body, "name": self.name, "tracked": True,
               "pos_mm": [round(1e3 * v, 4) for v in p], "quat_xyzw": [round(v, 7) for v in (*q[1:], q[0])]}
        if "untracked" in active:
            raw["tracked"] = False
        if "nan" in active:
            raw["pos_mm"] = [math.nan] * 3
        if "zero" in active:
            raw.update(pos_mm=[0.0] * 3, quat_xyzw=[0.0] * 4)
        if "other_body" in active:
            raw.update(id=self.body + 1, name="other")
        if "garbage" in active:
            raw = '{"frame": 12, "pos_mm": [nan,'
        rx = self._last_rx = max(t + self.delay + self.jitter * wait, self._last_rx)
        if "swap" in active:                       # every second frame arrives after the one behind it
            if self._held is None:
                self._held = raw
                return
            self._out.append((rx, raw))
            raw, self._held = self._held, None
        elif self._held is not None:
            self._out.append((rx, self._held))
            self._held = None
        self._out.append((rx, raw))
        if "duplicate" in active:
            self._out.append((rx, dict(raw) if isinstance(raw, dict) else raw))

    def read(self, now_ms: float) -> list[tuple[float, object]]:
        while (t := self.start + self.k * self.period) <= now_ms:
            self._make(t)
            self.k += 1
        out = []
        while self._out and self._out[0][0] <= now_ms:
            out.append(self._out.popleft())
        return out

    def close(self) -> None:
        pass
