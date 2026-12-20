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

from .clock import WRAP_MS, FcClock

KINDS = ("ATTITUDE", "LOCAL_POSITION_NED", "ATTITUDE_TARGET", "HEARTBEAT", "STATUSTEXT", "SYS_STATUS", "TIMESYNC")
SEQ_LATE = 32                    # a sequence number at most this far back is an old packet, not a gap of 224 and more
RESTART_MS = 1_000.0             # stamps that go back by more: an old packet, or the FC restarted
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


class _Sender:
    """What on_seq() knows about one sender."""
    __slots__ = ("seq", "fc", "n", "n_fc", "t", "since", "pending", "lost", "old", "marks")

    def __init__(self, seq: int, fc_ms: float | None):
        self.seq, self.fc, self.t = seq, fc_ms, 0.0               # newest number, newest stamp, the stamps made continuous
        self.n = self.n_fc = 0                                    # messages sent so far; at the newest stamp
        self.since = self.pending = self.lost = self.old = 0      # received, and lost, after that stamp; lost before it; old stamps in a row
        self.marks: deque = deque([(0.0, 0)] if fc_ms is not None else [], maxlen=40)        # (t, n) of the last 10 s

    def rate(self) -> float:
        """Messages sent per ms of the FC's clock; 0.0: not known yet."""
        (t0, n0), (t1, n1) = (self.marks[0], self.marks[-1]) if self.marks else ((0.0, 0), (0.0, 0))
        return (n1 - n0) / (t1 - t0) if t1 - t0 >= 1_000.0 else 0.0


def stamp_of(kind: str, msg) -> float | None:
    """The FC's time of a message that has one [ms]."""
    return float(msg.time_boot_ms) if kind in STAMPED else None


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
        self._senders: dict[tuple, _Sender] = {}
        self.seq_seen = self.seq_lost = 0
        self.excess = deque(maxlen=history)                       # one-way delay above its minimum [ms]
        self.gaps: dict[str, float] = {}                          # longest gap between arrivals [ms]
        self._rx: dict[str, float] = {}

    # ------------------------------------------------------------------ input
    def on_seq(self, sender: tuple, seq: int, fc_ms: float | None = None) -> None:
        """MAVLink sequence number (0..255) of any message of this sender, in the order received. fc_ms: the message's
        own time stamp, if it has one (stamp_of). The number goes round every 256 messages, so after a gap it does not
        tell how many are missing: the FC's clock does, from stamp to stamp. When the messages were received plays
        no part: a link or a computer that stood still delivers everything, or only the first part, in one go. Of a
        sender without time stamps whole rounds stay unseen."""
        self.seq_seen += 1
        s = self._senders.get(sender)
        if s is None:
            self._senders[sender] = _Sender(seq, fc_ms)
            return
        ahead = (seq - s.seq) & 0xFF                              # 1: the next one, 0: sent twice
        step = None if fc_ms is None or s.fc is None else (fc_ms - s.fc + WRAP_MS / 2) % WRAP_MS - WRAP_MS / 2
        if step is not None and step < -RESTART_MS:
            s.old += 1
            if s.old >= 3:                                        # not one old packet: the FC restarted, and so did its numbers
                self.seq_lost -= s.pending
                self._senders[sender] = _Sender(seq, fc_ms)
            return
        due = step * s.rate() if step and s.rate() else 0.0       # messages sent since the newest stamp, by the FC's clock
        if step is not None and step < 0 or due < 128 and (ahead == 0 or ahead >= 256 - SEQ_LATE):
            # overtaken on the way and counted as lost before, or sent twice
            if ahead and s.pending + s.lost:
                self.seq_lost -= 1
                s.pending, s.lost = (s.pending - 1, s.lost) if s.pending else (0, s.lost - 1)
            return
        ahead = ahead or 256
        s.seq, s.n, s.since = seq, s.n + ahead, s.since + 1
        s.pending += ahead - 1
        self.seq_lost += ahead - 1
        if fc_ms is None:
            return
        if step:
            if s.since <= 20 and due:                             # otherwise messages without a stamp came meanwhile, or the rate is not known
                more = 256 * max(0, round((due - (s.n - s.n_fc)) / 256))
                s.n, s.pending, self.seq_lost = s.n + more, s.pending + more, self.seq_lost + more
            elif s.since > 20:
                s.marks.clear()
            s.t += step
        if not s.marks or s.t - s.marks[-1][0] >= 250.0:
            s.marks.append((s.t, s.n))
        s.fc, s.n_fc, s.lost, s.pending, s.since, s.old = fc_ms, s.n, s.lost + s.pending, 0, 0, 0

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
            fc_ms = self.clock.one_way.unwrap(fc_ms)              # the uint32 may have gone round; kept without it
            if not self.clock.one_way.back:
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
