"""The MAVLink link of the ground loop: receives into FcTelemetry, and controls what may be sent.

TxGuard sits on the one function every pymavlink message goes through and lets through only what the level
allows; anything else raises TxBlocked and is counted:
  silent      nothing at all
  telemetry   heartbeat, TIMESYNC, reading parameters, asking for message rates. Nothing that arms, changes
              a mode or a parameter, or moves the vehicle
  control     everything (SITL runs)
The level can be lowered at any time but never raised.
"""
from __future__ import annotations

import select
import time

from pymavlink import mavutil

from .clock import ground_ms
from .telemetry import FIELDS, FcTelemetry, stamp_of

M = mavutil.mavlink
LEVELS = ("silent", "telemetry", "control")
TELEMETRY_TYPES = ("HEARTBEAT", "TIMESYNC", "PARAM_REQUEST_READ", "PARAM_REQUEST_LIST")
TELEMETRY_COMMANDS = (M.MAV_CMD_SET_MESSAGE_INTERVAL, M.MAV_CMD_REQUEST_MESSAGE)


class TxBlocked(RuntimeError):
    """A message the current level does not allow. It was not sent."""


class TxGuard:
    def __init__(self, m, level: str):
        if level not in LEVELS:
            raise ValueError(f"tx level {level!r} not in {LEVELS}")
        self.level, self.m = level, m
        self.sent: dict[str, int] = {}
        self.blocked: dict[str, int] = {}
        self._send = m.mav.send
        m.mav.send = self._guarded

    def lower(self, level: str) -> None:
        if LEVELS.index(level) > LEVELS.index(self.level):
            raise ValueError(f"tx level cannot be raised from {self.level} to {level}")
        self.level = level

    def allows(self, msg) -> bool:
        if self.level == "control":
            return True
        if self.level == "silent":
            return False
        typ = msg.get_type()
        return typ in TELEMETRY_TYPES or (typ == "COMMAND_LONG" and msg.command in TELEMETRY_COMMANDS)

    def _guarded(self, msg, *a, **k):
        typ = msg.get_type()
        if not self.allows(msg):
            self.blocked[typ] = self.blocked.get(typ, 0) + 1
            raise TxBlocked(f"{typ} not allowed at tx level {self.level!r}")
        self.sent[typ] = self.sent.get(typ, 0) + 1
        return self._send(msg, *a, **k)


def to_fields(m, msg) -> dict | None:
    """A received message as the plain dict FcTelemetry takes; None if it is not used."""
    kind = msg.get_type()
    if kind == "HEARTBEAT":                 # only the autopilot's own (not a GCS or a companion)
        if (msg.get_srcSystem() != m.target_system or msg.autopilot == M.MAV_AUTOPILOT_INVALID
                or msg.type == M.MAV_TYPE_GCS):
            return None
        return {"mode": mavutil.mode_string_v10(msg), "armed": bool(msg.base_mode & M.MAV_MODE_FLAG_SAFETY_ARMED)}
    names = FIELDS.get(kind)
    if names is None or (m.target_system and msg.get_srcSystem() != m.target_system):
        return None
    out = {n: getattr(msg, n) for n in names}
    if "q" in out:
        out["q"] = [float(v) for v in out["q"]]
    return out


class FcLink:
    """tx_level: see TxGuard. on_message(kind, fields, rx_ms): called for every message taken in
    (recorder). m: a pymavlink connection whose target_system is known (heartbeat seen) or set."""

    def __init__(self, m, tel: FcTelemetry, tx_level: str = "silent", on_message=None):
        self.m, self.tel, self.on_message = m, tel, on_message
        self.guard = TxGuard(m, tx_level)
        self._sync_ms = -1e12

    # ------------------------------------------------------------------ receive
    def _take(self, msg) -> None:
        rx = ground_ms()
        if msg.get_type() == "BAD_DATA":
            return
        self.tel.on_seq((msg.get_srcSystem(), msg.get_srcComponent()), msg.get_seq(), stamp_of(msg.get_type(), msg))
        f = to_fields(self.m, msg)
        if f is None:
            return
        kind = msg.get_type()
        self.tel.feed(kind, f, rx)
        if self.on_message:
            self.on_message(kind, f, rx)

    def drain(self) -> int:
        n = 0
        while (msg := self.m.recv_msg()) is not None:
            self._take(msg)
            n += 1
        return n

    def pump_until(self, deadline_ms: float) -> None:
        """Receive until the deadline on the ground clock, stamping messages as they arrive."""
        while True:
            self.drain()
            left = (deadline_ms - ground_ms()) / 1e3
            if left <= 0:
                return
            try:
                select.select([self.m.fd], [], [], left)
            except (OSError, ValueError, TypeError):       # no selectable descriptor (serial on Windows)
                time.sleep(min(left, 0.001))

    # ------------------------------------------------------------------ send
    def timesync(self, every_s: float = 0.5) -> None:
        now = ground_ms()
        if now - self._sync_ms >= every_s * 1e3:
            self._sync_ms = now
            self.m.mav.timesync_send(0, int(now * 1e6))

    def request_rates(self, hz: float, extra: dict | None = None) -> None:
        rates = {M.MAVLINK_MSG_ID_ATTITUDE: hz, M.MAVLINK_MSG_ID_LOCAL_POSITION_NED: hz,
                 M.MAVLINK_MSG_ID_ATTITUDE_TARGET: hz, M.MAVLINK_MSG_ID_SYS_STATUS: 2,
                 M.MAVLINK_MSG_ID_HEARTBEAT: 10, **(extra or {})}        # mode changes are seen within 0.1 s
        for mid, r in rates.items():
            self.m.mav.command_long_send(self.m.target_system, self.m.target_component,
                                         M.MAV_CMD_SET_MESSAGE_INTERVAL, 0, mid, int(1e6 / r), 0, 0, 0, 0, 0)

    def heartbeat(self) -> None:
        self.m.mav.heartbeat_send(M.MAV_TYPE_ONBOARD_CONTROLLER, M.MAV_AUTOPILOT_INVALID, 0, 0, 0)
