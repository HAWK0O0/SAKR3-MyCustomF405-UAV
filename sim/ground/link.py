"""The telemetry link of the ground program: it receives, and it can not command.

What may leave this computer depends on the level chosen at the start, and there are two:
  silent      nothing
  telemetry   a heartbeat once per second, TIMESYNC requests, requests for message rates
              (COMMAND_LONG with MAV_CMD_SET_MESSAGE_INTERVAL); with read_params also PARAM_REQUEST_READ and
              MAV_CMD_REQUEST_MESSAGE for the firmware version. All of them only ask for data
There is no third level, and no function in this package that builds a command for the vehicle. Two locks
stand behind that, one behind the other, for code that might be added later by mistake:
  client/fc_link.TxGuard   refuses the message where pymavlink builds it
  WireLock                 looks at the finished bytes, right before the port, and refuses every frame that is
                           not on the list above
"""
from __future__ import annotations

import os
import select
import threading
import time

from . import now_ms

LEVELS = ("silent", "telemetry")
HEARTBEAT, PARAM_REQUEST_READ, COMMAND_LONG, TIMESYNC = 0, 20, 76, 111          # MAVLink message ids
SET_MESSAGE_INTERVAL, REQUEST_MESSAGE = 511, 512                                # MAV_CMD
RATES = {"ATTITUDE": 30, "LOCAL_POSITION_NED": 32, "ATTITUDE_TARGET": 83}       # at fc.rate_hz
SLOW_RATES = {"HEARTBEAT": (0, 10.0), "SYS_STATUS": (1, 2.0)}                   # 10 Hz: a change of mode is seen at once
AUTOPILOT_VERSION = 148


def load():
    """pymavlink, with MAVLink 2 from the first message on, as the FC talks it."""
    os.environ.setdefault("MAVLINK20", "1")
    from pymavlink import mavutil

    import client.fc_link  # noqa: F401  (used below: not imported for the first time while the loop runs)
    return mavutil


class WriteRefused(RuntimeError):
    """A frame that this program must not send. It was not sent."""


class WireLock:
    """Takes the place of the connection's write()."""

    def __init__(self, write, level: str, read_params: bool = False):
        if level not in LEVELS:
            raise ValueError(f"tx level {level!r} not in {LEVELS}: this program only receives")
        self.level, self._write = level, write
        self.ids = {HEARTBEAT, TIMESYNC, COMMAND_LONG} | ({PARAM_REQUEST_READ} if read_params else set())
        self.commands = {SET_MESSAGE_INTERVAL} | ({REQUEST_MESSAGE} if read_params else set())
        self.sent = self.refused = 0

    def allows(self, buf) -> bool:
        """One complete MAVLink 1 or 2 frame on the list?"""
        b = bytes(buf)
        if self.level == "silent" or len(b) < 8:
            return False
        if b[0] == 0xFD and len(b) == 12 + b[1] + (13 if b[2] & 1 else 0):
            mid, payload = b[7] | b[8] << 8 | b[9] << 16, b[10:10 + b[1]]
        elif b[0] == 0xFE and len(b) == 8 + b[1]:
            mid, payload = b[5], b[6:6 + b[1]]
        else:
            return False
        if mid == COMMAND_LONG:                         # param1..7 (28 bytes), then the command; MAVLink 2 cuts zeros
            return int.from_bytes(payload[28:30].ljust(2, b"\0"), "little") in self.commands
        return mid in self.ids

    def __call__(self, buf):
        if not self.allows(buf):
            self.refused += 1
            raise WriteRefused(f"a frame that this program must not send was refused (tx level {self.level})")
        self.sent += 1
        return self._write(buf)


class MavLink:
    """A pymavlink connection behind the two locks. Opening (and opening again after a loss) happens in a
    thread, so the recording goes on meanwhile. m: an open connection, for tests."""

    def __init__(self, fc_cfg: dict, level: str = "silent", read_params: bool = False, m=None):
        if level not in LEVELS:
            raise ValueError(f"tx level {level!r} not in {LEVELS}: this program only receives")
        self.cfg, self.level, self.read_params = fc_cfg, level, read_params
        self.m = self._mav = None
        self.sent: dict[str, int] = {}                  # over all connections of this session
        self.blocked: dict[str, int] = {}
        self._refused = 0
        self.lock = self.guard = None
        load()                                          # takes half a second: not while the loop runs
        self.error: str | None = None
        self.opened = self.unusable = 0
        self.seen: set[int] = set()                     # MAVLink ids heard that are not the vehicle's
        self._opening: threading.Thread | None = None
        self._new = None
        self._retry = self._hb = self._sync = self._ask = -1e12
        self._ts1: set[int] = set()
        self._todo: list[str] = []
        if m is not None:
            self._adopt(m)

    # ------------------------------------------------------------------ connection
    def _open(self) -> None:
        mavutil = load()
        try:
            self._new = mavutil.mavlink_connection(self.cfg["address"], baud=self.cfg["baud"], retries=1,
                                                   source_system=self.cfg["source_system"],
                                                   source_component=mavutil.mavlink.MAV_COMP_ID_ONBOARD_COMPUTER)
        except Exception as e:                          # noqa: BLE001 - pyserial, socket: shown and tried again
            self.error = f"{self.cfg['address']}: {e}"

    def _adopt(self, m) -> None:
        m.target_system, m.target_component = self.cfg["system_id"], 1
        self.lock = WireLock(m.write, self.level, self.read_params)
        m.write = self.lock
        self._lock_messages(m)
        if hasattr(m, "handle_eof"):                    # tcp: the other side closed
            m.handle_eof = m.handle_disconnect = self._closed
        self.m, self.error, self._ask, self._todo, self._asked = m, None, -1e12, [], 0
        self.opened += 1

    def _lock_messages(self, m) -> None:
        """pymavlink makes a new m.mav, without the guard, when a connection opened for MAVLink 1 hears MAVLink 2."""
        from client.fc_link import TxGuard
        if m.mav is not self._mav:
            self._mav, self.guard = m.mav, TxGuard(m, self.level)
            self.guard.sent, self.guard.blocked = self.sent, self.blocked

    def _closed(self) -> None:
        raise ConnectionError("closed by the other side")

    def _drop(self, why: str) -> None:
        self.error = f"{self.cfg['address']}: {why}"
        try:
            self.m.close()
        except Exception:                               # noqa: BLE001
            pass
        self._refused += self.lock.refused
        self.m = self.lock = None

    def _connect(self, now: float) -> None:
        if self._opening is not None:
            if self._opening.is_alive():
                return
            self._opening = None
            if self._new is not None:
                self._adopt(self._new)
                self._new = None
                return
        if now - self._retry > 1_000.0:
            self._retry = now
            self._opening = threading.Thread(target=self._open, daemon=True)
            self._opening.start()

    def fds(self) -> list | None:
        """Descriptors to wait on; None if the port is open but has none (a serial port on Windows)."""
        return [] if self.m is None else None if self.m.fd is None else [self.m.fd]

    # ------------------------------------------------------------------ receive
    def read(self, now: float, tel=None) -> list[tuple[float, str, dict]]:
        """Everything that has arrived: (receive time, kind, fields). Lost messages are counted in tel."""
        if self.m is None:
            self._connect(now)
            return []
        out = []
        try:
            while (msg := self.m.recv_msg()) is not None:
                rx = now_ms()
                self._lock_messages(self.m)
                got = self._fields(msg, tel, rx)
                if got:
                    out.append((rx, *got))
        except Exception as e:                          # noqa: BLE001 - a broken link must not end the recording
            self._drop(str(e) or type(e).__name__)
        return out

    def _fields(self, msg, tel, rx) -> tuple[str, dict] | None:
        from client.fc_link import to_fields
        from client.telemetry import stamp_of
        kind = msg.get_type()
        if kind == "BAD_DATA" or kind.startswith("UNKNOWN"):
            self.unusable += 1
            return None
        if msg.get_srcSystem() != self.cfg["system_id"]:
            self.seen.add(msg.get_srcSystem())
            return None
        if tel is not None:
            tel.on_seq((msg.get_srcSystem(), msg.get_srcComponent()), msg.get_seq(), stamp_of(kind, msg))
        if kind == "PARAM_VALUE":
            return kind, {"param_id": msg.param_id, "param_value": float(msg.param_value)}
        if kind == "AUTOPILOT_VERSION":
            v = msg.flight_sw_version
            return kind, {"version": f"{v >> 24 & 255}.{v >> 16 & 255}.{v >> 8 & 255}", "type": v & 255,
                          "git": bytes(msg.flight_custom_version).rstrip(b"\0").decode("ascii", "replace")}
        if kind == "TIMESYNC" and (msg.tc1 == 0 or msg.ts1 not in self._ts1):
            return None                                 # the FC's own question, or the answer to another program
        f = to_fields(self.m, msg)
        return None if f is None else (kind, f)

    # ------------------------------------------------------------------ send: requests for data, nothing else
    def upkeep(self, now: float, att_hz: float | None = None, params=(), firmware=None) -> None:
        """Called once per step. att_hz: measured rate of the attitude; params, firmware: received so far."""
        if self.level == "silent" or self.m is None:
            return
        try:
            self._requests(now, att_hz, params, firmware)
        except OSError as e:                            # the connection broke since the last read()
            self._drop(str(e) or type(e).__name__)

    def _requests(self, now: float, att_hz, params, firmware) -> None:
        if getattr(self.m, "udp_server", False) and not self.m.clients:
            return                                      # it waits to be called: nobody to send to yet
        mav = self.m.mav
        if now - self._hb >= 1_000.0:
            self._hb = now
            mav.heartbeat_send(18, 8, 0, 0, 0)          # MAV_TYPE_ONBOARD_CONTROLLER, MAV_AUTOPILOT_INVALID
        if now - self._sync >= 200.0:
            self._sync, ts1 = now, int(now_ms() * 1e6)
            self._ts1.add(ts1)
            if len(self._ts1) > 500:
                self._ts1 = set(sorted(self._ts1)[-250:])
            mav.timesync_send(0, ts1)
        if now - self._ask >= 5_000.0:                  # again if the FC was restarted or the request got lost
            self._ask = now
            if att_hz is None or not 0.8 < att_hz / self.cfg["rate_hz"] < 1.25:
                for mid, hz in [(i, self.cfg["rate_hz"]) for i in RATES.values()] + list(SLOW_RATES.values()):
                    self._command(SET_MESSAGE_INTERVAL, mid, int(1e6 / hz))
            if self.read_params:
                self._asked += 1                        # a name this firmware does not know is never answered
                self._todo = [p for p in [*self.cfg["params"], *self.cfg["params_info"]] if p not in params and self._asked <= 4]
                if firmware is None and self._asked <= 4:
                    self._command(REQUEST_MESSAGE, AUTOPILOT_VERSION, 0)
        if self._todo:                                  # one per step
            mav.param_request_read_send(self.m.target_system, 1, self._todo.pop(0).encode(), -1)

    def _command(self, command: int, p1: float, p2: float) -> None:
        assert command in (SET_MESSAGE_INTERVAL, REQUEST_MESSAGE)
        self.m.mav.command_long_send(self.m.target_system, 1, command, 0, p1, p2, 0, 0, 0, 0, 0)

    def tx(self) -> dict:
        """For the manifest."""
        return {"level": self.level, "read_params": self.read_params, "sent": dict(self.sent),
                "refused": {**self.blocked, "at_the_wire": self._refused + (self.lock.refused if self.lock else 0)}}

    def close(self) -> None:
        if self.m is not None:
            self.m.close()
            self.m = None


class NoLink:
    """Mocap only (--fc none)."""
    error, level, opened = None, "silent", 0

    def fds(self):
        return []

    def read(self, now, tel=None):
        return []

    def upkeep(self, now, att_hz=None, params=(), firmware=None):
        pass

    def tx(self):
        return {"level": "silent", "sent": {}, "refused": {}}

    def close(self):
        pass


def wait_readable(fds: list | None, seconds: float) -> None:
    """Sleep until one of the descriptors has data, at most `seconds`. None: at most 1 ms, to look again."""
    if fds:
        try:
            select.select(fds, [], [], seconds)
            return
        except (OSError, ValueError):                   # closed meanwhile
            pass
    time.sleep(min(seconds, 0.001 if fds is None else 0.01))
