"""What the flight controller last said, independent of how it arrived.

FcTelemetry.feed(kind, fields, rx_ms) takes one decoded MAVLink message as a plain dict with its receive
time on the ground clock. The live receiver (client/fc_link.py) and the replay of a recorded session feed
the same class, so everything behind it behaves the same in both.

Out-of-order and repeated messages never replace newer data. Lost messages are counted from the MAVLink
sequence numbers, per sender.
"""
from __future__ import annotations

import math
from collections import defaultdict, deque
from dataclasses import dataclass

from .clock import FcClock

KINDS = ("ATTITUDE", "LOCAL_POSITION_NED", "ATTITUDE_TARGET", "HEARTBEAT", "STATUSTEXT", "SYS_STATUS", "TIMESYNC")
SEQ_LATE = 32                    # a sequence number at most this far back is an old packet, not a gap of 224 and more
STAMPED = ("ATTITUDE", "LOCAL_POSITION_NED", "ATTITUDE_TARGET")
FIELDS = {                                                        # what is kept (and recorded) of each kind
    "ATTITUDE": ("time_boot_ms", "roll", "pitch", "yaw", "rollspeed", "pitchspeed", "yawspeed"),
    "LOCAL_POSITION_NED": ("time_boot_ms", "x", "y", "z", "vx", "vy", "vz"),
    "ATTITUDE_TARGET": ("time_boot_ms", "q", "thrust"),
    "HEARTBEAT": ("mode", "armed"),
    "STATUSTEXT": ("severity", "text"),
    "SYS_STATUS": ("voltage_battery", "current_battery", "battery_remaining"),
    "TIMESYNC": ("tc1", "ts1"),
}


def quat_to_euler(q) -> tuple[float, float, float]:
    w, x, y, z = q
    return (math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)),
            math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x)))),
            math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


@dataclass
class Attitude:
    fc_ms: float
    rx_ms: float
    roll: float
    pitch: float
    yaw: float
    rate: tuple[float, float, float]


@dataclass
class LocalPosition:
    fc_ms: float
    rx_ms: float
    pos: tuple[float, float, float]
    vel: tuple[float, float, float]


@dataclass
class Echo:
    """The FC's active attitude target (ATTITUDE_TARGET)."""
    fc_ms: float
    rx_ms: float
    roll: float
    pitch: float
    yaw: float
    thrust: float


class FcTelemetry:
    def __init__(self, clock: FcClock | None = None, history: int = 4000):
        self.clock = clock or FcClock()
        self.att: Attitude | None = None
        self.lpn: LocalPosition | None = None
        self.echo: Echo | None = None
        self.echoes: deque = deque(maxlen=1000)                   # every target taken in, for the hover estimate
        self.mode: str | None = None
        self.armed = False
        self.mode_rx_ms: float | None = None
        self.mode_changes: list[tuple[float, str]] = []           # (rx_ms, mode)
        self.texts: list[tuple[float, str]] = []
        self.battery: dict | None = None
        self.last_rx_ms: float | None = None
        self.count: dict[str, int] = defaultdict(int)
        self.stale: dict[str, int] = defaultdict(int)             # out of order or repeated, not used
        self.bad = 0                                              # non-finite attitude / position
        self._seq: dict[tuple, int] = {}
        self._seq_rx: dict[tuple, tuple] = {}                     # first and newest receive time, messages sent between
        self.seq_seen = self.seq_lost = 0
        self._pause: tuple | None = None                          # an outage until the FC's clock tells how long it was
        self._fc_ms: float | None = None                          # newest time stamp of the FC, any message
        self.excess = deque(maxlen=history)                       # one-way delay above its minimum [ms]
        self.gaps: dict[str, float] = {}                          # longest gap between arrivals [ms]
        self._rx: dict[str, float] = {}

    # ------------------------------------------------------------------ input
    def on_seq(self, sender: tuple, seq: int, rx_ms: float | None = None) -> None:
        """MAVLink sequence number (0..255) of any message of this sender. rx_ms: its receive time. After a pause
        the number may have gone round: whether it did is decided by the FC's clock at the next time stamp
        (_outage). A link or a computer that stood still and then delivers everything has lost nothing."""
        self.seq_seen += 1
        if sender not in self._seq:
            self._seq[sender] = seq
            self._seq_rx[sender] = (rx_ms, rx_ms, 0)
            return
        lost = (seq - self._seq[sender] - 1) & 0xFF
        first, prev, n = self._seq_rx[sender]
        timed = rx_ms is not None and prev is not None
        outage = timed and n >= 50 and prev > first and rx_ms - prev > 500.0
        if lost >= 255 - SEQ_LATE and not outage:                 # overtaken on the way, counted as lost before; or sent twice
            self.seq_lost = max(0, self.seq_lost - (lost != 255))
            return
        if outage:
            self._pause = (sender, n / (prev - first), lost, self._fc_ms)           # messages per ms so far
        if timed:
            self._seq_rx[sender] = (first, rx_ms, n + lost + 1)
        self.seq_lost += lost
        self._seq[sender] = seq

    def _outage(self, fc_ms: float) -> None:
        """The first time stamp after a pause: how many times did the sequence number go round meanwhile?"""
        (sender, rate, lost, before), self._pause = self._pause, None
        if before is None or fc_ms <= before:
            return
        more = 256 * max(0, round(((fc_ms - before) * rate - 1 - lost) / 256))
        first, prev, n = self._seq_rx[sender]
        self._seq_rx[sender] = (first, prev, n + more)
        self.seq_lost += more

    def feed(self, kind: str, f: dict, rx_ms: float) -> bool:
        """One message; returns True if it was taken in."""
        self.last_rx_ms = rx_ms
        self.count[kind] += 1
        if kind in self._rx:
            self.gaps[kind] = max(self.gaps.get(kind, 0.0), rx_ms - self._rx[kind])
        self._rx[kind] = rx_ms
        if kind in STAMPED:
            fc_ms = float(f["time_boot_ms"])
            resets = self.clock.resets
            self.clock.on_stamp(fc_ms, rx_ms)
            if self.clock.resets != resets:                       # the FC rebooted: what it said before is void
                self.att = self.lpn = self.echo = None
                self.echoes.clear()
                self._pause = None
            fc_ms = self.clock.one_way.unwrap(fc_ms)              # the uint32 may have gone round; kept without it
            if not self.clock.one_way.back:
                if self._pause is not None:
                    self._outage(fc_ms)
                self._fc_ms = fc_ms
                self.excess.append(rx_ms - fc_ms - self.clock.one_way.offset)
            return getattr(self, "_" + kind.lower())(f, fc_ms, rx_ms)
        if kind == "HEARTBEAT":
            mode = f.get("mode")
            if mode != self.mode:
                self.mode_changes.append((rx_ms, mode))
            self.mode, self.armed, self.mode_rx_ms = mode, bool(f.get("armed")), rx_ms
        elif kind == "STATUSTEXT":
            self.texts.append((rx_ms, str(f.get("text", ""))))
        elif kind == "SYS_STATUS":
            v, c = f.get("voltage_battery"), f.get("current_battery")
            self.battery = {"voltage_v": None if v in (None, 0, 65535) else v / 1e3,
                            "current_a": None if c in (None, -1) else c / 1e2,
                            "remaining_pct": f.get("battery_remaining"), "rx_ms": rx_ms}
        elif kind == "TIMESYNC":
            if f["tc1"] == 0:                                     # the FC asking us, not an answer
                return False
            return self.clock.on_timesync(f["ts1"] / 1e6, f["tc1"] / 1e6, rx_ms)
        return True

    def _newer(self, kind: str, old, fc_ms: float) -> bool:
        if old is not None and fc_ms <= old.fc_ms:
            self.stale[kind] += 1
            return False
        return True

    def _attitude(self, f, fc_ms, rx_ms) -> bool:
        vals = [float(f[k]) for k in ("roll", "pitch", "yaw", "rollspeed", "pitchspeed", "yawspeed")]
        if not self._newer("ATTITUDE", self.att, fc_ms):
            return False
        if not all(map(math.isfinite, vals)):
            self.bad += 1                                         # kept: the supervisor must see and refuse it
        self.att = Attitude(fc_ms, rx_ms, *vals[:3], tuple(vals[3:]))
        return True

    def _local_position_ned(self, f, fc_ms, rx_ms) -> bool:
        if not self._newer("LOCAL_POSITION_NED", self.lpn, fc_ms):
            return False
        self.lpn = LocalPosition(fc_ms, rx_ms, tuple(float(f[k]) for k in ("x", "y", "z")),
                                 tuple(float(f[k]) for k in ("vx", "vy", "vz")))
        return True

    def _attitude_target(self, f, fc_ms, rx_ms) -> bool:
        if not self._newer("ATTITUDE_TARGET", self.echo, fc_ms):
            return False
        self.echo = Echo(fc_ms, rx_ms, *quat_to_euler(f["q"]), float(f["thrust"]))
        self.echoes.append(self.echo)
        return True

    # ------------------------------------------------------------------ views
    def age_ms(self, what, now_ms: float) -> float:
        """Age of a stamped item at now_ms: now minus its time of measurement on the ground clock.
        inf if there is none."""
        if what is None:
            return math.inf
        g = self.clock.to_ground(what.fc_ms)
        return now_ms - g if math.isfinite(g) else math.inf

    def stats(self) -> dict:
        ex = sorted(self.excess)
        total = self.seq_seen + self.seq_lost
        return {"messages": dict(self.count), "not_used": dict(self.stale), "non_finite": self.bad,
                "lost": self.seq_lost, "loss_frac": self.seq_lost / total if total else 0.0,
                "gap_max_ms": dict(self.gaps),
                "delay_excess_p50_ms": ex[len(ex) // 2] if ex else None,
                "delay_excess_p95_ms": ex[min(len(ex) - 1, int(0.95 * len(ex)))] if ex else None,
                "delay_excess_max_ms": ex[-1] if ex else None, "clock": self.clock.status()}
