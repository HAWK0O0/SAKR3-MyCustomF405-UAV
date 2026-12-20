"""A vehicle, its flight controller and a mocap system, simulated well enough to try this program on a laptop.

It produces what the program receives on site: telemetry messages and mocap frames with delay, jitter, loss
and the faults one has to expect. The flight itself is a point mass with a first-order attitude response
under the hand-tuned law of client/controller.py. That makes the signals plausible; it is no model to tune
or compare a law on (that is the SITL simulation's job).

World      the flight: sits on the floor, takes off, hovers, flies the task when told to, lands. `bench`
           instead lies still and is then carried by hand: forward, right, up, tilted (for `check --axes`)
SimLink    the telemetry of that flight, in the place of link.MavLink (same process, no MAVLink)
serve()    the same over real MAVLink and the mocap bridge's UDP port, for the program in another terminal
"""
from __future__ import annotations

import math
import re
from collections import deque

import numpy as np

from client.controller import G, PDGains, PDPositionController, Setpoint, State
from client.mocap_io import FrameMap, SimSource, euler_to_quat
from client.state_source import wrap_pi
from client.telemetry import STAMPED

from .reference import task_fn

FC_OFFSET_MS = 60_000.0              # the FC was switched on this long before the session
HEADING_DEG = 12.0                   # its compass points this far from the mocap axes
HOVER = 0.52                         # thrust that carries the vehicle
STEP_MS = 5.0
FLOOR_Z = -0.05                      # centre of the vehicle when it stands
START_XY = (0.12, -0.08)

# what can go wrong, as [t_s, dur_s, kind, arg] after the start; telemetry kinds: outage, mode. The numbers of
# `typical` are the placeholders of scenarios/indoor/_site.yaml
FAULTS = {
    "none": {"link": (0.005, 0.0, 0.0), "mocap": (0.005, 0.0, 0.0), "events": []},
    "typical": {"link": (0.008, 0.004, 0.01), "mocap": (0.010, 0.001, 0.002), "events": []},
    "demo": {"link": (0.008, 0.004, 0.01), "mocap": (0.010, 0.001, 0.002), "events": [
        [18, 0.4, "untracked", None], [21, 0.3, "other_body", None], [24, 0.3, "nan", None], [27, 0.5, "jump", (0.4, 0, 0)],
        [30, 1.0, "outage", None], [34, 0.2, "duplicate", None], [35, 0.2, "swap", None], [37, 0.4, "zero", None],
        [40, 0.4, "frozen", None], [43, 0.1, "garbage", None], [46, 0.0, "restart", None], [50, 0.0, "mode", "ALT_HOLD"]]},
}


def _s(u: float) -> float:
    u = min(max(u, 0.0), 1.0)
    return u * u * (3 - 2 * u)


class World:
    """Pose, attitude target and state of the vehicle, advanced in fixed steps from the time start_ms."""

    def __init__(self, cfg: dict, start_ms: float, seed: int = 1, go_after_s: float | None = None, bench: bool = False):
        self.t0, self.bench, self.go_after = start_ms, bench, go_after_s
        self.height = cfg["task"]["height_m"]
        self.xy = tuple(a + b for a, b in zip(cfg["task"]["handover_xy_m"], START_XY))
        self.fn, self.dur = task_fn(cfg["tasks"][cfg["task"]["name"]])
        self.rng = np.random.default_rng([seed, 0xF1])
        self.law = PDPositionController(HOVER, PDGains(ki_xy=0.2))
        self.n = 0
        self.p, self.v = [*self.xy, FLOOR_Z], [0.0, 0.0, 0.0]
        self.rpy, self.rate, self.tgt = [0.0, 0.0, 0.05], [0.0, 0.0, 0.0], (0.0, 0.0, 0.05, 0.0)
        self.armed, self.mode, self.t_go, self.t_land = False, "LOITER", None, None
        self.texts: list[str] = []
        self.battery = 12.4
        self.past: deque = deque(maxlen=int(2_000 / STEP_MS))      # (t_ms, pos, rpy) for the cameras

    def go(self, now_ms: float) -> None:
        if self.t_go is None and self.armed:
            self.t_go = (now_ms - self.t0) / 1e3

    def _ref(self, t: float) -> Setpoint:
        x, y = self.xy
        if self.t_land is not None:
            return Setpoint((x, y, -self.height + (self.height + FLOOR_Z) * _s((t - self.t_land) / 5)), 0.05)
        z = FLOOR_Z - (self.height + FLOOR_Z) * _s((t - 3.0) / 4)
        if self.t_go is None:
            return Setpoint((x, y, z), 0.05)
        p, v, a = self.fn(min(t - self.t_go, self.dur))
        return Setpoint((x + p[0], y + p[1], z + p[2]), 0.05, v, a)

    def _carry(self, t: float) -> None:
        """The bench: 12 s still, then 0.5 m forward, right and up, tilted to the right and nose up, back."""
        go = lambda a: _s((t - a) / 2)                                              # noqa: E731
        c, s = math.cos(0.05), math.sin(0.05)
        f, r = 0.5 * go(12) - 0.5 * go(34), 0.5 * go(18) - 0.5 * go(34)
        pos = [self.xy[0] + c * f - s * r, self.xy[1] + s * f + c * r, FLOOR_Z - 0.5 * go(24) + 0.5 * go(37)]
        rpy = [math.radians(25) * (go(28) - go(30.5)), math.radians(20) * (go(31) - go(33.5)), 0.05]
        self.v = [(a - b) / (STEP_MS / 1e3) for a, b in zip(pos, self.p)]
        self.rate = [(a - b) / (STEP_MS / 1e3) for a, b in zip(rpy, self.rpy)]
        self.p, self.rpy = pos, rpy

    def advance(self, now_ms: float) -> None:
        h = STEP_MS / 1e3
        while (ms := self.t0 + self.n * STEP_MS) <= now_ms:
            t = self.n * h
            self.n += 1
            if self.bench:
                self._carry(t)
            else:
                self._fly(t, h)
            self.past.append((ms, tuple(self.p), tuple(self.rpy)))

    def _fly(self, t: float, h: float) -> None:
        if not self.armed and t >= 2.5 and self.t_land is None:
            self.armed = True
            self.texts.append("Arming motors")
        if self.go_after is not None and t >= self.go_after and self.t_go is None and self.armed:
            self.t_go = t
        if self.t_go is not None and self.t_land is None and t > self.t_go + self.dur + 3:
            self.t_land = t
        if self.armed and self.t_land is not None and t > self.t_land + 7:
            self.armed = False
            self.texts.append("Disarming motors")
        if not self.armed:
            self.v, self.rate, self.tgt = [0.0] * 3, [0.0] * 3, (0.0, 0.0, self.rpy[2], 0.0)
            return
        self.battery -= h * 0.004
        s = State(t, tuple(self.p), tuple(self.v), *self.rpy, tuple(self.rate))
        c = self.law.step(s, self._ref(t), h)
        self.tgt = (c.roll, c.pitch, c.yaw, c.thrust)
        k = 1 - math.exp(-h / 0.12)                                                  # attitude response
        new = [a + k * wrap_pi(b - a) for a, b in zip(self.rpy, self.tgt)]
        self.rate = [wrap_pi(b - a) / h for a, b in zip(self.rpy, new)]
        self.rpy = new
        (sr, sp, sy), (cr, cp, cy) = map(math.sin, new), map(math.cos, new)
        f = G * c.thrust / HOVER
        acc = (-f * (cr * sp * cy + sr * sy), -f * (cr * sp * sy - sr * cy), G - f * cr * cp)
        gust = self.rng.standard_normal(3) * 0.15
        for i in range(3):
            self.v[i] += (acc[i] + gust[i]) * h
            self.p[i] += self.v[i] * h
        if self.p[2] > FLOOR_Z:                                                      # the floor
            self.p[2], self.v = FLOOR_Z, [0.0] * 3

    def pose(self, t_ms: float):
        """(position, (roll, pitch, yaw)) at a recent time, for SimSource."""
        self.advance(t_ms)
        if not self.past:
            return None
        i = int(round((t_ms - self.past[0][0]) / STEP_MS))
        return self.past[min(max(i, 0), len(self.past) - 1)][1:]

    # ---- what the FC says
    def messages(self, k: int) -> list[tuple[str, dict]]:
        """Telemetry of the k-th 20 ms period after the start."""
        ms = int(FC_OFFSET_MS + k * 20)
        d = math.radians(HEADING_DEG)
        c, s = math.cos(d), math.sin(d)
        turn = lambda v: (c * v[0] - s * v[1], s * v[0] + c * v[1], v[2])           # noqa: E731
        n = self.rng.standard_normal(6)
        drift = 0.0005 * k * 0.02                                                   # the EKF drifts, 0.5 mm/s
        x, y, z = turn(self.p)
        vx, vy, vz = turn(self.v)
        r, p, yaw = (a + 0.002 * e for a, e in zip(self.rpy, n))
        out = [("ATTITUDE", dict(time_boot_ms=ms, roll=r, pitch=p, yaw=wrap_pi(yaw + d), rollspeed=self.rate[0] + 0.01 * n[3],
                                 pitchspeed=self.rate[1] + 0.01 * n[4], yawspeed=self.rate[2] + 0.01 * n[5])),
               ("LOCAL_POSITION_NED", dict(time_boot_ms=ms, x=x + drift, y=y, z=z - FLOOR_Z, vx=vx, vy=vy, vz=vz)),
               ("ATTITUDE_TARGET", dict(time_boot_ms=ms, q=list(euler_to_quat(self.tgt[0], self.tgt[1], wrap_pi(self.tgt[2] + d))),
                                        thrust=self.tgt[3]))]
        if k % 5 == 0:
            out.append(("HEARTBEAT", dict(mode=self.mode, armed=self.armed)))
        if k % 25 == 0:
            out.append(("SYS_STATUS", dict(voltage_battery=int(1e3 * self.battery), current_battery=1800 if self.armed else 40,
                                           battery_remaining=90)))
        while self.texts:
            out.append(("STATUSTEXT", dict(severity=6, text=self.texts.pop(0))))
        return out


class SimLink:
    """Telemetry of a World with delay [s], mean jitter [s] and loss, never out of order. Answers the clock
    requests that a real link would (round trip = twice the delay)."""
    error, level, opened = None, "silent", 1

    def __init__(self, world: World, link=(0.0, 0.0, 0.0), events=(), params=None, seed: int = 1):
        self.w, (self.delay, self.jit, self.drop) = world, (1e3 * link[0], 1e3 * link[1], link[2])
        self.outages = [e for e in events if e[2] == "outage"]
        self.modes = sorted(e for e in events if e[2] == "mode")
        self.params, self.rng = dict(params or {}), np.random.default_rng([seed, 0x117])
        self.k, self.seq, self.last_rx = 0, 0, -math.inf
        self.asks = True                     # False: the clock and parameter requests come from outside (serve)
        self.q: deque = deque()

    def _arrive(self, t: float) -> float | None:
        """When something sent at t arrives; None if it is lost."""
        lost = self.rng.random() < self.drop
        wait = self.rng.exponential(1.0) * self.jit
        if lost or any(a <= (t - self.w.t0) / 1e3 < a + d for a, d, *_ in self.outages):
            return None
        return t + self.delay + wait

    def _send(self, t: float, kind: str, f: dict) -> None:
        rx, self.seq = self._arrive(t), (self.seq + 1) & 0xFF
        if rx is not None:
            self.last_rx = rx = max(rx, self.last_rx)
            self.q.append((rx, self.seq, kind, f))

    def read(self, now: float, tel=None) -> list[tuple[float, str, dict]]:
        w = self.w
        while (t := w.t0 + self.k * 20.0) <= now:
            w.advance(t)
            while self.modes and (t - w.t0) / 1e3 >= self.modes[0][0]:
                w.mode = self.modes.pop(0)[3]
            for kind, f in w.messages(self.k):
                self._send(t, kind, f)
            if self.asks and self.k % 10 == 0:                     # a clock request of this program
                there = self._arrive(t)
                if there is not None:
                    self._send(there, "TIMESYNC", dict(tc1=int((there - w.t0 + FC_OFFSET_MS) * 1e6), ts1=int(t * 1e6)))
            if self.asks and self.k == 50:
                for name, v in self.params.items():
                    self._send(t, "PARAM_VALUE", dict(param_id=name, param_value=float(v)))
            self.k += 1
        out = []
        while self.q and self.q[0][0] <= now:
            rx, seq, kind, f = self.q.popleft()
            if tel is not None:
                tel.on_seq((1, 1), seq, f["time_boot_ms"] if kind in STAMPED else None)
            out.append((rx, kind, f))
        return out

    def command(self, now: float, text: str) -> None:
        """The simulated pilot flies the same figure at the same time. (A real link has no such function.)"""
        if text == "go":
            self.w.go(now)

    def fds(self):
        return None

    def upkeep(self, now, att_hz=None, params=(), firmware=None):
        pass

    def tx(self):
        return {"level": "silent", "sent": {}, "refused": {}, "simulated": True}

    def close(self):
        pass


def make(cfg: dict, start_ms: float, faults: str = "typical", seed: int = 1, bench: bool = False,
         go_after_s: float | None = None) -> tuple[World, SimLink, SimSource]:
    f, mc = FAULTS[faults], cfg["mocap"]
    w = World(cfg, start_ms, seed, go_after_s, bench)
    params = {**cfg["fc"]["params"], "MOT_THST_HOVER": HOVER, "FS_GCS_ENABLE": 0, "MAV_GCS_SYSID": 255, "MAV_GCS_SYSID_HI": 0}
    tele = [e for e in f["events"] if e[2] in ("outage", "mode")]
    body = mc["body_id"] if isinstance(mc["body_id"], int) else 1
    src = SimSource(w.pose, start_ms, FrameMap(mc["axes"], mc["origin_m"], mc["body_yaw_deg"], mc["marker_to_centre_m"]),
                    rate_hz=mc["rate_hz"], delay_ms=1e3 * f["mocap"][0], jitter_ms=1e3 * f["mocap"][1], drop_prob=f["mocap"][2],
                    faults=[tuple(e) for e in f["events"] if e not in tele], body_id=body, seed=seed)
    return w, SimLink(w, f["link"], tele, params, seed), src


def serve(cfg: dict, seconds: float, faults: str, seed: int, fc_to: str, mocap_to: tuple[str, int], clock, sleep,
          bench: bool = False, go_after_s: float = 40.0, log=print) -> None:
    """The simulated FC as a real MAVLink system on UDP and the mocap as the bridge's JSON lines. Answers
    TIMESYNC, rate and parameter requests like ArduCopter; anything else it receives is counted and shown."""
    import json
    import socket

    from pymavlink import mavutil
    if not re.fullmatch(r"udpout:(127\.\d+\.\d+\.\d+|localhost):\d+", fc_to):
        raise ValueError(f"--fc-to {fc_to!r}: the simulated flight controller speaks on this computer only, udpout:127.0.0.1:<port>")
    M = mavutil.mavlink
    modes = {v: k for k, v in mavutil.mode_mapping_acm.items()}
    start = clock()
    w, link, src = make(cfg, start, faults, seed, bench, go_after_s)
    m = mavutil.mavlink_connection(fc_to, source_system=cfg["fc"]["system_id"], source_component=1)
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    down: deque = deque()                                          # requests on their way to the FC
    odd: dict[str, int] = {}
    known = {"HEARTBEAT", "TIMESYNC", "PARAM_REQUEST_READ"}
    link.asks = False
    log(f"simulated FC sends MAVLink to {fc_to}, simulated mocap to udp {mocap_to[0]}:{mocap_to[1]}, for {seconds:g} s")
    nums: list[int] = []                                           # sequence numbers, so that losses show in them
    counter = type("Seq", (), {"on_seq": staticmethod(lambda sender, seq, fc_ms: nums.append(seq))})
    while (now := clock()) - start < seconds * 1e3:
        nums.clear()
        for i, (_, kind, f) in enumerate(link.read(now, counter)):
            m.mav.seq = nums[i]
            if kind == "HEARTBEAT":
                m.mav.heartbeat_send(M.MAV_TYPE_QUADROTOR, M.MAV_AUTOPILOT_ARDUPILOTMEGA,
                                     M.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED | (M.MAV_MODE_FLAG_SAFETY_ARMED if f["armed"] else 0),
                                     modes[f["mode"]], M.MAV_STATE_ACTIVE)
            elif kind == "ATTITUDE":
                m.mav.attitude_send(*(f[k] for k in ("time_boot_ms", "roll", "pitch", "yaw", "rollspeed", "pitchspeed", "yawspeed")))
            elif kind == "LOCAL_POSITION_NED":
                m.mav.local_position_ned_send(*(f[k] for k in ("time_boot_ms", "x", "y", "z", "vx", "vy", "vz")))
            elif kind == "ATTITUDE_TARGET":
                m.mav.attitude_target_send(f["time_boot_ms"], 0, f["q"], 0, 0, 0, f["thrust"])
            elif kind == "SYS_STATUS":
                m.mav.sys_status_send(0, 0, 0, 0, f["voltage_battery"], f["current_battery"], f["battery_remaining"], 0, 0, 0, 0, 0, 0)
            elif kind == "STATUSTEXT":
                m.mav.statustext_send(f["severity"], f["text"].encode())
            elif kind == "TIMESYNC":
                m.mav.timesync_send(f["tc1"], f["ts1"])
            elif kind == "AUTOPILOT_VERSION":
                m.mav.autopilot_version_send(0, 4 << 24 | 7 << 16 | 3 << 8 | 255, 0, 0, 0, list(b"simulate"), [0] * 8, [0] * 8, 0, 0, 0)
            elif kind == "PARAM_VALUE":
                m.mav.param_value_send(f["param_id"].encode(), f["param_value"], 9, len(link.params), 0)
        try:
            while (msg := m.recv_msg()) is not None:
                at = link._arrive(now)
                if at is not None:
                    down.append((at, msg))
        except ConnectionError:                                    # nobody listens yet (Windows reports that here)
            pass
        while down and down[0][0] <= now:
            msg = down.popleft()[1]
            kind = msg.get_type()
            if kind == "TIMESYNC" and msg.tc1 == 0:
                link._send(now, "TIMESYNC", dict(tc1=int((now - start + FC_OFFSET_MS) * 1e6), ts1=msg.ts1))
            elif kind == "PARAM_REQUEST_READ" and msg.param_id in link.params:
                link._send(now, "PARAM_VALUE", dict(param_id=msg.param_id, param_value=float(link.params[msg.param_id])))
            elif kind == "COMMAND_LONG" and msg.command == 512 and msg.param1 == 148:
                link._send(now, "AUTOPILOT_VERSION", {})
            elif kind == "COMMAND_LONG" and msg.command == 511:
                pass                                               # it sends at the rates this program asks for anyway
            elif kind not in known:
                odd[kind] = odd.get(kind, 0) + 1
                log(f"the simulated FC received something it should not have: {kind}")
        for _, raw in src.read(now):
            sock.sendto((raw if isinstance(raw, str) else json.dumps(raw)).encode() + b"\n", mocap_to)
        sleep(0.001)
    log("simulation over" + (f"; unexpected messages: {odd}" if odd else "; it received only requests for data"))
