"""Clocks of the ground computer, the flight controller and the mocap system.

Every control step of the ground loop (client/pipeline.py) runs at one time on the ground computer's own
monotonic clock. Data from elsewhere are mapped to that clock before anything is compared:

  flight controller   time_boot_ms, through FcClock (TIMESYNC round trips, one-way stamps as a bound)
  mocap               receive time minus the latency the system reports (client/mocap_io.py)

so the age of each stream is judged on its own, and a late telemetry packet can no longer make a fresh
mocap sample look as if it came from the future.

All times here are milliseconds (float).
"""
from __future__ import annotations

import math
import time
from collections import deque

WRAP_MS = float(1 << 32)          # time_boot_ms is a uint32
RESET_N, RESET_MS = 3, 300.0      # one old datagram with several messages is not a reboot


def ground_ms() -> float:
    """The ground computer's monotonic clock [ms]. Not wall time: never steps back."""
    return time.monotonic() * 1e3


class OffsetFilter:
    """Maps a remote clock to the ground clock from one-way stamps: offset = min(rx - remote).

    The smallest difference over the window belongs to the packet that waited least, so the result is the
    true offset plus the smallest transport delay. The window follows a slow drift. A remote clock that
    stays behind by more than reset_ms for RESET_N stamps and RESET_MS (the FC rebooted) clears the filter and is
    counted in `resets`; before that they are old packets that came very late, and left out (`back` > 0); the
    uint32 wrap of time_boot_ms is undone; packets that arrive out of order are used, they cannot lower
    the minimum wrongly.
    """

    def __init__(self, window_ms: float = 10_000.0, reset_ms: float = 1_000.0):
        self.window_ms, self.reset_ms = window_ms, reset_ms
        self._q: deque = deque()          # (rx, offset), offsets increasing: the head is the minimum
        self._newest: float | None = None
        self._wraps = 0.0
        self.resets = self.back = 0

    def unwrap(self, remote_ms: float) -> float:
        r = remote_ms + self._wraps
        if self._newest is not None and self._newest - r > WRAP_MS / 2:
            self._wraps += WRAP_MS
            r += WRAP_MS
        return r

    def update(self, remote_ms: float, rx_ms: float) -> float:
        """Take in one stamp; returns the offset (ground - remote) after it."""
        r = self.unwrap(float(remote_ms))
        self.back = self.back + 1 if self._newest is not None and self._newest - r > self.reset_ms else 0
        if self.back == 1:
            self._back_rx = rx_ms
        if 0 < self.back < RESET_N or self.back and rx_ms - self._back_rx < RESET_MS:
            return self._q[0][1]
        if self.back:
            self._q.clear()
            self._newest, self.back = None, 0
            self.resets += 1
        self._newest = r if self._newest is None else max(self._newest, r)
        off = rx_ms - r
        while self._q and self._q[-1][1] >= off:
            self._q.pop()
        self._q.append((rx_ms, off))
        while self._q[0][0] < rx_ms - self.window_ms:
            self._q.popleft()
        return self._q[0][1]

    @property
    def offset(self) -> float | None:
        return self._q[0][1] if self._q else None


class FcClock:
    """time_boot_ms <-> ground clock.

    TIMESYNC: the request carries the ground time ts1, the answer the FC's time tc1. The offset lies in
    [ts1 - tc1, rx - tc1]; the middle is used, so the error is at most half the round trip, and the
    exchange with the shortest round trip of the window decides. Without an answer (a link that does not
    forward TIMESYNC) the one-way offset is used; it is too large by the smallest telemetry delay.
    """

    def __init__(self, window_ms: float = 10_000.0):
        self.window_ms = window_ms
        self.one_way = OffsetFilter(window_ms)
        self._sync: deque = deque()       # (rx, rtt, offset)
        self.rtts: deque = deque(maxlen=2000)
        self._resets_seen = 0

    def on_stamp(self, fc_ms: float, rx_ms: float) -> None:
        self.one_way.update(fc_ms, rx_ms)
        if self.one_way.resets != self._resets_seen:       # rebooted: old round trips are void
            self._resets_seen = self.one_way.resets
            self._sync.clear()

    def on_timesync(self, ts1_ms: float, tc1_ms: float, rx_ms: float) -> bool:
        """An answer to our own request. Returns False if it is not usable."""
        rtt = rx_ms - ts1_ms
        if not (0 <= rtt <= 5_000.0) or tc1_ms <= 0:
            return False
        self._sync.append((rx_ms, rtt, 0.5 * (ts1_ms + rx_ms) - tc1_ms))
        self.rtts.append(rtt)
        while self._sync and self._sync[0][0] < rx_ms - self.window_ms:
            self._sync.popleft()
        return True

    @property
    def resets(self) -> int:
        return self.one_way.resets

    @property
    def offset(self) -> float | None:
        """ground - FC [ms], or None before the first stamp."""
        ow = self.one_way.offset
        if not self._sync:
            return ow
        off = min(self._sync, key=lambda s: s[1])[2]
        # a one-way stamp bounds the offset from above: nothing arrives before it was sent
        return off if ow is None else min(off, ow)

    @property
    def uncertainty_ms(self) -> float:
        """Half the best round trip; inf while only one-way stamps exist."""
        return 0.5 * min(s[1] for s in self._sync) if self._sync else math.inf

    def to_ground(self, fc_ms: float) -> float:
        """fc_ms: as FcTelemetry keeps it, the uint32 wrap undone."""
        off = self.offset
        return math.nan if off is None else float(fc_ms) + off

    def to_fc(self, g_ms: float) -> float:
        """Without the uint32 wrap; a message to the FC needs it modulo 2^32."""
        off = self.offset
        return math.nan if off is None else g_ms - off

    def status(self) -> dict:
        r = sorted(self.rtts)
        return {"offset_ms": self.offset, "uncertainty_ms": self.uncertainty_ms, "resets": self.resets,
                "n_sync": len(r), "rtt_p50_ms": r[len(r) // 2] if r else None,
                "rtt_p95_ms": r[min(len(r) - 1, int(0.95 * len(r)))] if r else None,
                "rtt_max_ms": r[-1] if r else None}
