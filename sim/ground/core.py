"""What the ground program computes, as a function of what it received and when: nothing here reads a clock,
opens a link or a file. The live program (live.py) and the replay of a session (replay.py) both drive it:

    core.start(t0)                                 session begins
    core.on_fc(rx_ms, kind, fields)                every telemetry message, in the order received
    core.on_mocap(rx_ms, frame)                    every mocap frame
    core.command(now_ms, "engage")                 what the user asked for
    row = core.tick(now_ms)                        one control step: one line of ticks.csv.gz

Phases (column `phase`):
  record   recording only: state, ages and limits, no law
  wait     shadow mode before it is engaged: the same, and whether a handover would be accepted
  align    engage was asked for: heading offset and hover thrust are measured over mocap.align_window_s
  hold     the laws run; the reference stays where the vehicle was. The active law can be changed
  run      the reference flies the task once, then hold again

The laws' commands end in the row. There is no method here, and none in the modules it uses, that could
send one.
"""
from __future__ import annotations

import json
import math
from types import SimpleNamespace

import numpy as np

from client.controller import Command, Setpoint
from client.law_manager import LawManager
from client.laws import make_law
from client.mocap_io import MocapInput
from client.pipeline import GroundPipeline, HandoverWindow, handover_problems
from client.state_source import MocapState, wrap_pi
from client.telemetry import FcTelemetry

from . import config as C
from .reference import Reference

NAN = math.nan
COMMANDS = ("engage", "go", "stop", "select", "mark")
CMD_COLUMNS = ("cmd_roll", "cmd_pitch", "cmd_yaw", "cmd_thrust", "cmd_yaw_fc")
PARTS = ("roll", "pitch", "yaw", "thrust")
TEXT_COLUMNS = ("reason", "fc_mode", "phase", "law")
LIVE_ONLY = ("compute_us", "late_ms", "client_us")      # timing of this computer: a replay cannot repeat it
REASON_HOLD_MS = 500.0                                  # a limit counts as left after this long without it


class NoLaw:
    """Stands in while no law is engaged. Its output is taken out of the row again."""

    def step(self, state, setpoint, dt) -> Command:
        return Command(0.0, 0.0, 0.0, 0.0)


class TappedState(MocapState):
    """MocapState whose last reading can be looked at again in the same step (handover window)."""
    reading = None

    def step(self, t_ms: float):
        self.reading = super().step(t_ms)
        return self.reading


class TaskMargin:
    """Distances of the task's reference to the fence and height limits, from any start point. The stopping
    points of Supervisor.reference_margin() are worked out once, not in the middle of a live loop."""

    def __init__(self, sup, fn, duration: float, dt: float = 0.1):
        self.sup, self.pts = sup, []
        for i in range(int(round(duration / dt)) + 1):
            p, v, a = fn(i * dt)
            self.pts.append((p, sup.stop_point(p, v, a), i * dt))

    def at(self, origin) -> dict:
        lim, o = self.sup.lim, origin
        out = {"fence_m": math.inf, "fence_stop_m": math.inf, "alt_m": math.inf, "alt_stop_m": math.inf, "t_worst_s": 0.0}
        for p, (sx, sy, sa), t in self.pts:
            d, a, a_stop = self.sup.fence_distance(o[0] + sx, o[1] + sy), -(o[2] + p[2]), sa - o[2]
            if d < out["fence_stop_m"]:
                out["fence_stop_m"], out["t_worst_s"] = d, t
            out["fence_m"] = min(out["fence_m"], self.sup.fence_distance(o[0] + p[0], o[1] + p[1]))
            out["alt_m"] = min(out["alt_m"], a - lim.alt_min_m, lim.alt_max_m - a)
            out["alt_stop_m"] = min(out["alt_stop_m"], a_stop - lim.alt_min_m, lim.alt_max_m - a_stop)
        return out


class Core:
    def __init__(self, cfg: dict, mode: str = "shadow", emit=None):
        if mode not in ("record", "shadow"):
            raise ValueError(f"mode {mode!r}")
        self.cfg, self.mode = cfg, mode
        self.events: list[tuple[float, str, str]] = []
        self._emit = emit
        self.rate = cfg["loop"]["rate_hz"]
        self.tel = FcTelemetry()
        self.params: dict[str, float] = {}                # PARAM_VALUE as received
        self.firmware: dict | None = None
        self.mocap = MocapInput(C.input_settings(cfg))
        self.sup = C.supervisor(cfg)
        self.task = cfg["tasks"][cfg["task"]["name"]]
        ref = Reference((0.0, 0.0, 0.0), 0.0, self.task)
        self.task_margin = TaskMargin(self.sup, ref.fn, ref.duration)
        self.law_names = tuple(cfg["laws"]["list"]) if mode == "shadow" else ()
        self.law_info: dict = {}
        if mode == "shadow":                              # a law that cannot be built is found now, not in flight
            self._build_laws(0.5, "trial, no flight")
        self.idle = "record" if mode == "record" else "wait"
        self.phase = self.idle
        self.t0_ms: float | None = None
        self.handover: dict | None = None                 # newest complete window
        self.problems: list[str] = ["nothing measured yet"]
        self.engaged: dict | None = None                  # what the laws were started with
        self.laws: LawManager | None = None
        self.ref: Reference | None = None
        self.row: dict | None = None
        self._n_modes = self._n_texts = self._n_resets = self._n_fc_resets = 0
        self._armed = False
        self._reason_ms: float | None = None

    def emit(self, now_ms: float, kind: str, text: str) -> None:
        self.events.append((now_ms, kind, text))
        if self._emit:
            self._emit(now_ms, kind, text)

    # ------------------------------------------------------------------ inputs
    def start(self, t0_ms: float) -> None:
        self.t0_ms = t0_ms
        self.emit(t0_ms, "session", "start")              # the exact zero of `t`, for the replay
        self._idle(t0_ms)

    def on_fc(self, rx_ms: float, kind: str, f: dict) -> None:
        if kind == "PARAM_VALUE":
            self.params[f["param_id"]] = f["param_value"]
        elif kind == "AUTOPILOT_VERSION":
            self.firmware = f
        elif kind != "LINK":                              # LINK: this program's own count of lost messages
            self.tel.feed(kind, f, rx_ms)

    def on_mocap(self, rx_ms: float, raw) -> None:
        self.mocap.feed(raw, rx_ms)

    def command(self, now_ms: float, text: str) -> tuple[bool, str]:
        """Carry out one request; (done, why not). Recorded either way: a replay repeats it."""
        self.emit(now_ms, "command", text)
        what, _, arg = text.partition(" ")
        ok, why = self._command(now_ms, what, arg.strip())
        if not ok:
            self.emit(now_ms, "refused", f"{text}: {why}")
        return ok, why

    def _command(self, now: float, what: str, arg: str) -> tuple[bool, str]:
        if what == "mark":
            return True, ""
        if what not in COMMANDS:
            return False, f"unknown, have {', '.join(COMMANDS)}"
        if self.mode != "shadow":
            return False, "this session only records"
        if what == "engage":
            if self.phase != "wait":
                return False, f"already in phase {self.phase}"
            self._phase(now, "align")
            self._new_window()
        elif what == "stop":
            if self.phase == "wait":
                return False, "nothing is engaged"
            self._idle(now)
        elif what == "go":
            if self.phase != "hold":
                return False, f"only from hold, now {self.phase}"
            self.ref.go((now - self.t0_ms) / 1e3)
            self._phase(now, "run")
        elif what == "select":
            if self.laws is None:
                return False, "no law is engaged"
            self.laws.allow_switch = self.phase == "hold"
            ok, why = self.laws.select(arg)
            return ok, why + (" while the reference moves" if why == "switching is locked" else "")
        return True, ""

    # ------------------------------------------------------------------ phases
    def _phase(self, now: float, name: str) -> None:
        if name != self.phase:
            self.phase = name
            self.emit(now, "phase", name)

    def _new_window(self) -> None:
        self.win = HandoverWindow(self.tel, SimpleNamespace(step=lambda t: self.state.reading),
                                  hover_cfg=self.cfg["laws"]["hover_estimate"], echo_hz=self.cfg["fc"]["rate_hz"])
        self.win_n = 0

    def _idle(self, now: float) -> None:
        """No law: the pipeline keeps working out state, ages and limits."""
        mc = self.cfg["mocap"]
        self.state = TappedState(self.mocap, mc, self.cfg["safety"]["mocap_timeout_s"])
        delta = math.radians(self.handover["delta0_deg"]) if self.handover and self.handover["n"] else 0.0
        self.aligned = bool(self.handover and self.handover["n"])
        nowhere = Setpoint((NAN, NAN, NAN), NAN, (NAN, NAN, NAN), (NAN, NAN, NAN))
        self.pipe = GroundPipeline(self.tel, self.state, NoLaw(), self.sup, lambda t: nowhere, rate_hz=self.rate,
                                   yaw_offset=delta, delta0=delta, require_mode=None)
        self.pipe.start(self.t0_ms)
        self.laws = self.ref = self.engaged = None
        self._new_window()
        self._phase(now, self.idle)

    def _build_laws(self, hover: float, source: str) -> LawManager:
        lc, built, weighed = self.cfg["laws"], {}, C.weighing(self.cfg)
        for name, entry in lc["list"].items():
            built[name], self.law_info[name] = make_law(entry, hover, weighed, source)
        return LawManager(built, lc["active"], shadow=tuple(built), blend_s=lc["blend_s"])

    def _engage(self, now: float, h: dict) -> None:
        prior, th = self.cfg["laws"]["hover_thrust"], h["fc_thrust"]
        hover = th["mean"] if prior == "fc_out" else float(prior)
        missing = [w for w, bad in (("no mocap position", h["pos"] is None), ("no heading offset", not h["n"]),
                                    (f"no hover thrust from the FC ({', '.join(th['reasons'])}); set laws.hover_thrust to a "
                                     "number for tests without flying", not hover)) if bad]
        if missing:
            self.emit(now, "refused", "engage: " + "; ".join(missing))
            return self._idle(now)
        delta = math.radians(h["delta0_deg"])
        self.ref = Reference(h["pos"], wrap_pi(h["yaw_fc"] - delta), self.task)
        self.laws = self._build_laws(hover, "the FC's own thrust in the hover just before" if prior == "fc_out" else "laws.hover_thrust")
        self.pipe = GroundPipeline(self.tel, self.state, self.laws, C.supervisor(self.cfg, h["pos"]), self.ref,
                                   rate_hz=self.rate, yaw_offset=delta, delta0=delta, require_mode=None, hover=th["mean"])
        self.pipe.start(self.t0_ms)
        self.engaged = {"ground_ms": now, "origin": list(self.ref.origin), "yaw": self.ref.yaw, "hover_thrust": hover,
                        "delta0_deg": h["delta0_deg"], "sd_deg": h["sd_deg"], "fc_thrust": {k: th[k] for k in ("ok", "sd", "n", "expected")}, "task": self.cfg["task"]["name"],
                        "margin": self.task_margin.at(h["pos"]), "problems": list(self.problems)}
        self.emit(now, "handover", json.dumps(self.engaged))
        self._phase(now, "hold")

    def _window(self, now: float) -> None:
        """One more step of the handover window; judge it when it is full."""
        self.win.tick(now)
        self.win_n += 1
        if self.win_n < max(2, int(self.cfg["mocap"]["align_window_s"] * self.rate)):
            return
        h = self.handover = self.win.result()
        self._new_window()
        mc, tk = self.cfg["mocap"], self.cfg["task"]
        why = handover_problems(h, mc, self.sup, expect_deg=mc["offset_expect_deg"], planned_xy=tk["handover_xy_m"],
                                tol_m=tk["handover_tol_m"], margin=self.task_margin.at(h["pos"]) if h["pos"] else None,
                                need_thrust=self.cfg["laws"]["hover_thrust"] == "fc_out", need_mode=None)
        self.problems = why
        if self.phase == "align":
            self._engage(now, h)
        elif self.phase == self.idle and h["n"]:
            self.pipe.delta0 = self.pipe.yaw_offset = math.radians(h["delta0_deg"])
            self.aligned = True

    # ------------------------------------------------------------------ one step
    def tick(self, now_ms: float) -> dict:
        t = (now_ms - self.t0_ms) / 1e3
        if self.phase == "run" and not self.ref.moving(t):
            self._phase(now_ms, "hold")
        idle = self.laws is None
        if idle:
            if self.state.fault:                          # e.g. stamped ahead of the clock: start it again
                self.emit(now_ms, "mocap", f"state restarted after: {self.state.fault}")
                self._idle(now_ms)
            last, att = self.mocap.last, self.tel.att
            if not self.aligned and last and att:         # no window yet: the first pair gives the heading offset
                self.pipe.delta0 = self.pipe.yaw_offset = wrap_pi(att.yaw - last["rpy"][2])
                self.aligned = True
        phase, active = self.phase, self.laws.active if self.laws else ""
        if self.laws:
            self.laws.shadow_out = {}                     # a step without a state runs no law
        tk = self.pipe.tick(now_ms)
        row = tk.row
        if idle:
            row.update(dict.fromkeys(CMD_COLUMNS, NAN), clamped=False)
        row["phase"], row["law"] = phase, active
        for n in self.law_names:
            out = self.laws.shadow_out.get(n) if self.laws and n != active else None
            ok = isinstance(out, Command)
            for p in PARTS:
                row[f"shadow_{n}_{p}"] = float(getattr(out, p)) if ok else NAN
        self._window(now_ms)
        self._notice(now_ms, row)
        self.row = row
        return row

    def _notice(self, now: float, row: dict) -> None:
        """Things worth a line in events.jsonl."""
        tel = self.tel
        for rx, mode in tel.mode_changes[self._n_modes:]:
            old = tel.mode_changes[self._n_modes - 1][1] if self._n_modes else None
            self._n_modes += 1
            self.emit(now, "mode", f"{mode}" if old is None else f"{old} -> {mode}, not by this program")
        if tel.armed != self._armed:
            self._armed = tel.armed
            self.emit(now, "armed", "armed" if tel.armed else "disarmed")
        for rx, text in tel.texts[self._n_texts:]:
            self._n_texts += 1
            self.emit(now, "fc_text", text)
        if tel.clock.resets != self._n_fc_resets:
            self._n_fc_resets = tel.clock.resets
            self.emit(now, "clock", "the FC's clock stepped back: it was restarted")
        if self.mocap.count["source_resets"] != self._n_resets:
            self._n_resets = self.mocap.count["source_resets"]
            self.emit(now, "mocap", "the mocap source was restarted (frame number or time fell back)")
        if self.laws is None:
            self._reason_ms = None
        elif row["reason"]:
            if self._reason_ms is None:
                self.emit(now, "limit", f"a law in control would be stopped here: {row['reason']}")
            self._reason_ms = now
        elif self._reason_ms is not None and now - self._reason_ms > REASON_HOLD_MS:
            self._reason_ms = None
            self.emit(now, "limit", "all checks passed again")

    def summary(self) -> dict:
        """For the manifest."""
        return {"clock": self.tel.clock.status(), "fc": self.tel.stats(), "mocap": self.mocap.stats(),
                "params": self.params, "firmware": self.firmware, "laws": self.law_info,
                "mocap_rejected_jumps": self.state.rejected if self.t0_ms is not None else 0}


def plan(core: Core, n: int = 400) -> list | None:
    """The reference of the task from the engaged point, for drawing: [[x, y, z], ...]."""
    if core.ref is None:
        return None
    return [[round(v, 3) for v in core.ref.at(core.ref.duration * i / (n - 1)).pos] for i in np.arange(n)]
