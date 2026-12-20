"""Fly one scenario with a live view.

    python tools/live_server.py                      # once, in its own terminal; prints the page's address
    python runner/fly_live.py scenarios/tasks/push.yaml [--to HOST:PORT] [--seed S] [--speedup X]
                                                        [--setup-speedup X]

--setup-speedup 10 runs boot, takeoff and landing at 10x (the FC needs about 40 s of its own time before
it arms: sensor calibration, GPS, EKF) and the outer loop at the scenario's speedup. It sets
run.setup_speedup of the scenario, as a scenario file can.

The flight is the one runner/run.py flies (this script calls run_scenario). In addition, what the client
sees on its MAVLink link goes out as UDP datagrams, one JSON object each, to the live server, and the
replay viewer draws the flight while it is flown. After the landing the run is exported for the viewer
(analysis/replay.py) and the page turns into the replay of this flight, with truth and metrics.

The flight is not touched. Nothing is requested from or sent to the FC, and no file of the flight
version (runner/manifest.py: client/, runner/run.py, ...) is changed, so finished batch runs stay
reusable. This script wraps names run_scenario() uses, without changing what they do:
  client.mav.connect      + a receive hook on the link (pymavlink message_hooks): position, attitude,
                            the FC's active target, mode and armed state, as the client receives them anyway
  runner.run.setpoint_fn  + remembers the handover point and yaw, for the reference shown live
  runner.run.OuterLoop    + the loop time of each step (start of the loop, events) and the end of the loop
  runner.run.GroundFlight + the same for loop.clock: ground, and the state the law used in each step
The publisher runs in the control process without a thread: one non-blocking sendto() per published
sample (25 Hz FC time), after the step's command has been sent. With no server listening the datagrams
go nowhere. An error in the publisher switches it off for the rest of the run; it never reaches the flight.

Live is the FC's EKF estimate: the true position exists only in the .BIN log, after the flight. With
loop.clock: ground it is the motion-capture position the law used, in the mocap frame like the reference;
before and after the loop the EKF, after it shifted to where the mocap saw the vehicle last.
TODO: with loop.clock: fc and state_source mocap the live position is still the EKF in its own frame, so with
frame_yaw_deg != 0 it does not line up with the reference live (the replay afterwards does).
Runs go to the batch "live" (~/uavsim_runs/live/<run_id>), apart from the batch results.

Datagrams (all carry the session id "sid"):
  start  the scenario in words (analysis/labels.py), wind, altitude, duration,
         the site (net, fence) of a ground-clock run                               resent every 2 s,
                                                                                   like hand and ev
  s      one state sample: ms (FC time), p [n, e, d] and a [roll, pitch, yaw] of the EKF, mode, armed;
         during the outer loop also sp [n, e, d] (reference) and c [roll, pitch, yaw, thrust] (the FC's
         active target)
  hand   start of the outer loop: origin, t0_ms, the planned reference path, gusts  resent every 2 s
  ev     an event of the scenario as it is applied, or the loop's trip
  phase  "after": the outer loop has ended
  done   the flight is analysed; file = the run exported for the viewer
"""
from __future__ import annotations

import functools
import json
import socket
import sys
import time
import uuid
from pathlib import Path

SIM = Path(__file__).resolve().parents[1]
if str(SIM) not in sys.path:
    sys.path.insert(0, str(SIM))

from analysis import labels  # noqa: E402
from analysis.replay import site_info  # noqa: E402
from client import mav  # noqa: E402
from runner import run as rr  # noqa: E402
from runner.disturbance import GustProfile  # noqa: E402
from runner.scenario import load_scenario  # noqa: E402

M = mav.M
DEFAULT_TO = "127.0.0.1:14650"
PERIOD_MS = 40          # one state sample per 40 ms of FC time
RESEND_S = 2.0          # start / hand again, for a server (or a page) that came later
MAX_POINTS = 400        # reference path and gust table: a datagram holds 64 KB


def _quiet(fn):
    """A publisher method never raises into the flight: the first error switches the live view off."""
    @functools.wraps(fn)
    def wrapped(self, *a, **k):
        if not self.ok:
            return None
        try:
            return fn(self, *a, **k)
        except Exception as e:      # noqa: BLE001
            self.ok = False
            try:
                self.log(f"live view switched off: {e!r}")
            except Exception:       # noqa: BLE001
                pass
            return None
    return wrapped


def _thin(seq, n: int = MAX_POINTS) -> list:
    seq = list(seq)
    step = max(1, -(-len(seq) // n))
    return seq[::step]


class Live:
    def __init__(self, to: str, sc: dict, run_id: str, batch: str, log=print):
        host, _, port = to.rpartition(":")
        self.addr, self.log, self.ok = (host or "127.0.0.1", int(port)), log, True
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setblocking(False)
        self.sid = uuid.uuid4().hex[:10]
        self.sc, self.task = sc, sc["task"]
        self.duration = float(self.task["duration_s"])
        self.att = self.tgt = self.mode = None
        self.armed = False
        self.last_ms = self.pub_ms = self.t0_ms = None
        self.sp_fn, self.in_loop, self.hand_tail = None, False, None
        self.row, self.shift = None, (0.0, 0.0, 0.0)      # ground loop: last step, mocap - EKF position
        self.pending = sorted(self.task["events"], key=lambda e: e["t_s"])
        self.resend, self.resend_wall = [], time.monotonic()
        run = sc["run"]
        self._keep({"k": "start", "sid": self.sid, "wall": time.time(), "run_id": run_id, "batch": batch,
                    "name": sc.get("name"), "alt_m": self.task["alt_m"], "duration_s": self.duration,
                    "wind": sc["environment"]["wind"], "band_m": sc["metrics"]["band_m"],
                    "site": site_info(sc) if sc["loop"]["clock"] == "ground" else None,
                    "text": {"title": labels.task_title(sc.get("name")), "summary": labels.summary(sc),
                             "facts": labels.facts(sc, None, run.get("seed"), run.get("speedup"))}})

    # ---- sending
    def _send(self, raw: bytes | None):
        if raw:
            try:
                self.sock.sendto(raw, self.addr)
            except OSError:         # nobody listening, buffer full: a lost sample, nothing else
                pass

    def _pack(self, obj: dict) -> bytes | None:
        try:
            return json.dumps(obj, separators=(",", ":"), allow_nan=False).encode()
        except ValueError:          # a non-finite number: this sample is not shown
            return None

    def _keep(self, obj: dict | bytes):
        raw = obj if isinstance(obj, bytes) else self._pack(obj)
        if raw:
            self.resend.append(raw)
            self._send(raw)

    # ---- the link
    def attach(self, m):
        m.message_hooks.append(self.on_msg)

    @_quiet
    def on_msg(self, m, msg):
        typ = msg.get_type()
        if typ == "ATTITUDE":
            self.att = msg
        elif typ == "ATTITUDE_TARGET":
            self.tgt = msg
        elif typ == "HEARTBEAT":
            if (msg.get_srcSystem() == m.target_system and msg.autopilot != M.MAV_AUTOPILOT_INVALID
                    and msg.type != M.MAV_TYPE_GCS):
                self.mode = mav.mavutil.mode_string_v10(msg)
                self.armed = bool(msg.base_mode & M.MAV_MODE_FLAG_SAFETY_ARMED)
        elif typ == "LOCAL_POSITION_NED":
            ms = self.last_ms = msg.time_boot_ms
            if self.pub_ms is not None and 0 <= ms - self.pub_ms < PERIOD_MS - 2:
                return
            self.pub_ms = ms
            p = [v + d for v, d in zip((msg.x, msg.y, msg.z), self.shift)]
            if self.in_loop and self.row is not None and self.row["x"] == self.row["x"]:
                q = [self.row[k] for k in "xyz"]
                self.shift = tuple(a - b for a, b in zip(q, (msg.x, msg.y, msg.z)))
                p = q
            f = {"k": "s", "sid": self.sid, "ms": ms, "p": [round(v, 4) for v in p],
                 "mode": self.mode, "armed": self.armed}
            att = self.att
            if att is not None:
                yaw = att.yaw                          # in a turned mocap frame: the heading the law used
                if self.in_loop and self.row is not None and self.row["yaw"] == self.row["yaw"]:
                    yaw = self.row["yaw"]
                f["a"] = [round(att.roll, 4), round(att.pitch, 4), round(yaw, 4)]
            if self.in_loop:
                t = (ms - self.t0_ms) / 1e3
                if 0 <= t <= self.duration:
                    f["sp"] = [round(float(v), 4) for v in self.sp_fn(t).pos]
                    tg = self.tgt
                    if tg is not None:
                        r, p, y = mav.quat_to_euler(tg.q)
                        f["c"] = [round(r, 4), round(p, 4), round(y, 4), round(tg.thrust, 4)]
            self._send(self._pack(f))
            wall = time.monotonic()
            if wall - self.resend_wall > RESEND_S:
                self.resend_wall = wall
                for raw in self.resend:
                    self._send(raw)

    # ---- the flight procedure
    @_quiet
    def handover(self, origin, yaw: float, sp_fn):
        """Before the loop starts: the reference as planned and the gusts, packed now (not inside a step)."""
        self.sp_fn = sp_fn
        n = min(MAX_POINTS, max(2, int(self.duration / 0.1) + 1))
        plan = [[round(float(v), 3) for v in sp_fn(self.duration * i / (n - 1)).pos] for i in range(n)]
        sc, gusts = self.sc, None
        gu, wind = sc["environment"]["gusts"], sc["environment"]["wind"]
        if gu["sigma_ms"] > 0:      # the same profile the runner draws: it depends only on the scenario
            tb = GustProfile(wind["speed_ms"], wind["dir_deg"], gu["sigma_ms"], gu["tau_s"], gu["rate_hz"],
                             self.duration, int(sc["run"]["seed"])).table()
            gusts = {"t": [round(float(v), 3) for v in _thin(tb["t"])],
                     "wx": [round(float(v), 3) for v in _thin(tb["air_e"])],
                     "wy": [round(float(v), 3) for v in _thin(tb["air_n"])]}
        raw = self._pack({"k": "hand", "sid": self.sid, "origin": [float(v) for v in origin], "yaw": float(yaw),
                          "plan": plan, "gusts": gusts})
        self.hand_tail = raw[1:] if raw else None

    @_quiet
    def step(self, t: float):
        """Once per control step, after the command has been sent."""
        if self.t0_ms is None:
            if self.last_ms is None or self.hand_tail is None:
                return
            self.t0_ms = self.last_ms - int(round(t * 1000))     # this step's sample is the last one received
            self.in_loop = True
            self._keep(b'{"t0_ms":%d,' % self.t0_ms + self.hand_tail)
        while self.pending and t >= self.pending[0]["t_s"]:
            ev = self.pending.pop(0)
            raw = json.dumps({k: v for k, v in ev.items() if k != "t_s"}, separators=(",", ":"))
            out = {"k": "ev", "sid": self.sid, "t": round(t, 3), "label": labels.event_text(ev), "raw": raw,
                   "kind": "push" if "push" in ev else "theta" if "derate" in ev else "param"}
            if "push" in ev:
                p = ev["push"]
                out.update(vec=[p.get("e", 0), p.get("n", 0), -p.get("d", 0)], ms=p["ms"])
            self._keep(out)         # resent like start / hand: an event is not lost to a server that was away

    @_quiet
    def loop_end(self, trip: str | None, trip_t: float | None):
        self.in_loop = False
        if trip:
            self._keep({"k": "ev", "sid": self.sid, "t": trip_t, "kind": "trip", "raw": trip,
                        "label": labels.fill(labels.L("外环停止：{w}", "outer loop stopped: {w}"),
                                             w=labels.trip_text(trip))})
        self._send(self._pack({"k": "phase", "sid": self.sid, "p": "after"}))

    def done(self, summary: dict):
        """After the analysis: export the run for the viewer, so the page can turn into its replay."""
        file = error = None
        try:
            from analysis.replay import export_run
            rd = Path(summary["run_dir"])
            f = rd / "replay_live.json"
            f.write_text(json.dumps(export_run(rd), separators=(",", ":")), encoding="utf-8")
            file = str(f)
        except Exception as e:      # noqa: BLE001
            error = repr(e)
            self.log(f"live view: no replay of this run ({error})")
        try:
            self._send(self._pack({"k": "done", "sid": self.sid, "file": file, "error": error}))
        except Exception:           # noqa: BLE001
            pass


def fly(sc: dict, run_id: str, batch: str, instance: int, live: Live, log=print) -> dict:
    """run_scenario() with the live publisher looking on (see the module text for what is wrapped)."""
    connect0, setpoint0, loop0, ground0 = mav.connect, rr.setpoint_fn, rr.OuterLoop, rr.GroundFlight

    def connect(*a, **k):
        m = connect0(*a, **k)
        live.attach(m)
        return m

    def setpoint_fn(task, origin, yaw):
        live.handover(origin, yaw, setpoint0(task, origin, yaw))      # its own instance of the reference
        return setpoint0(task, origin, yaw)

    def outer_loop(*a, step_hook=None, **k):
        def hook(t):
            if step_hook:
                step_hook(t)
            live.step(t)
        loop = loop0(*a, step_hook=hook, **k)
        run0 = loop.run

        def run(duration_s):
            res = run0(duration_s)
            live.loop_end(res.trip, res.trip_t)
            return res
        loop.run = run
        return loop

    class Ground(ground0):
        def fly(self, step_hook, duration_s):
            tick0 = self.pipe.tick

            def tick(now_ms):
                tk = tick0(now_ms)
                live.row = tk.row
                return tk

            def hook(t):
                step_hook(t)
                live.step(t)
            self.pipe.tick = tick
            res = super().fly(hook, duration_s)
            live.loop_end(res.trip, res.trip_t)
            return res

    mav.connect, rr.setpoint_fn, rr.OuterLoop, rr.GroundFlight = connect, setpoint_fn, outer_loop, Ground
    try:
        summary = rr.run_scenario(sc, run_id, batch, instance, log)
    finally:
        mav.connect, rr.setpoint_fn, rr.OuterLoop, rr.GroundFlight = connect0, setpoint0, loop0, ground0
    live.done(summary)
    return summary


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(description="fly one scenario with a live view (tools/live_server.py)")
    ap.add_argument("scenario")
    ap.add_argument("--to", default=DEFAULT_TO, metavar="HOST:PORT", help=f"live server (default {DEFAULT_TO})")
    ap.add_argument("--instance", type=int, default=0)
    ap.add_argument("--speedup", type=float)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--setup-speedup", type=float, metavar="X",
                    help="speedup for boot, takeoff and landing only (run.setup_speedup), e.g. 10")
    ap.add_argument("--batch", default="live")
    a = ap.parse_args()
    sc = load_scenario(a.scenario)
    if a.speedup:
        sc["run"]["speedup"] = a.speedup
    if a.seed is not None:
        sc["run"]["seed"] = a.seed
    if a.setup_speedup:
        sc["run"]["setup_speedup"] = a.setup_speedup
    rid = f"{sc['name']}__s{sc['run']['seed']}_x{sc['run']['speedup']:g}"
    log = lambda x: print(f"[{rid}] {x}", flush=True)  # noqa: E731
    log(f"live view -> udp {a.to} (page: the address tools/live_server.py printed)")
    s = fly(sc, rid, a.batch, a.instance, Live(a.to, sc, rid, a.batch, log), log)
    print(json.dumps(s, indent=2, default=str))
    v = rr.verdict(s)
    print(f"[{rid}] verdict: {v} (completed={s['completed']} pass={s['pass']} landed={s['landed']})", flush=True)
    return rr.EXIT[v]


if __name__ == "__main__":
    sys.exit(main())
